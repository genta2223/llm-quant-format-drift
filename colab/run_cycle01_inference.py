"""Cycle 01 Overnight Colab GPU Inference Runner (`colab/run_cycle01_inference.py`).

Unattended, crash-safe runner for Quantization Format Drift:
  - 4 ungated HF models in order: smollm2_1p7b -> qwen25_3b -> phi35_mini -> qwen25_7b
  - 3 precisions: fp16, int8, nf4 (12 runs x 600 prompts = 7,200 inference records)
  - Greedy decoding: do_sample=False, max_new_tokens=96, 0 training updates
  - Per-(model, precision) checkpoint save & resume in results/cycle01_colab/
  - Explicit gc.collect() + torch.cuda.empty_cache() before and after each run
  - Length-sorted batching with exact order restoration + automatic OOM backoff (32 -> 16 -> 8 -> 4)
  - Exits with code 0 ONLY if all requested runs complete cleanly.

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

DEFAULT_DRIVE_REPO = Path("/content/drive/MyDrive/LLM量子化書式研究/llm-quant-format-drift")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_repo_root(arg_root: str | None) -> Path:
    if arg_root:
        return Path(arg_root).resolve()
    if DEFAULT_DRIVE_REPO.exists():
        return DEFAULT_DRIVE_REPO
    return Path(__file__).resolve().parent.parent


def detect_chat_template_mode(tokenizer: Any, sys_prompt: str, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            _ = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return "chat_template_system_user"
        except Exception:
            try:
                _ = tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"{sys_prompt}\n\n{user_prompt}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return "chat_template_merged_user"
            except Exception:
                return "plain_fallback"
    return "plain_fallback"


def render_chat_prompt(tokenizer: Any, sys_prompt: str, user_prompt: str, mode: str) -> str:
    if mode == "chat_template_system_user":
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if mode == "chat_template_merged_user":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{sys_prompt}\n\n{user_prompt}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"System: {sys_prompt}\nUser: {user_prompt}\nAssistant:"


def run_prompts_length_sorted(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[dict[str, Any]],
    sys_prompts: dict[str, str],
    template_mode: str,
    batch_size_init: int,
    max_new_tokens: int,
    run_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rendered_list: list[str] = []
    out_records: list[dict[str, Any]] = []
    for p in prompts:
        sp = sys_prompts[p["task"]]
        rendered_list.append(render_chat_prompt(tokenizer, sp, p["prompt_text"], template_mode))
        out_records.append({
            "prompt_id": p["prompt_id"],
            "task": p["task"],
            "shot": int(p["shot"]),
            "item_idx": int(p["item_idx"]),
            "gold": p["gold"],
            "gold_strict_str": p["gold_strict_str"],
        })

    total_n = len(rendered_list)
    order = sorted(range(total_n), key=lambda i: len(rendered_list[i]))
    cur_bs = batch_size_init
    oom_fallbacks = 0
    pos = 0
    batch_idx = 0

    while pos < total_n:
        batch_indices = order[pos : pos + cur_bs]
        batch_texts = [rendered_list[i] for i in batch_indices]
        try:
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            prompt_len = int(enc["input_ids"].shape[1])
            attn_lens = enc["attention_mask"].sum(dim=1).tolist()

            with torch_mod.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_only = gen[:, prompt_len:]
            decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

            for bi, raw_out in enumerate(decoded):
                orig_i = batch_indices[bi]
                gen_ids = gen_only[bi].tolist()
                out_len = sum(1 for tid in gen_ids if tid != tokenizer.pad_token_id)
                out_records[orig_i]["raw_output"] = raw_out
                out_records[orig_i]["input_tokens"] = int(attn_lens[bi])
                out_records[orig_i]["output_tokens"] = int(out_len)

            pos += len(batch_texts)
            batch_idx += 1
            if batch_idx % 5 == 0 or pos >= total_n:
                el = time.perf_counter() - t0
                rate = pos / max(el, 1e-9)
                eta = (total_n - pos) / max(rate, 1e-9)
                print(
                    f"  [{run_tag}] {pos}/{total_n} ({100.0 * pos / total_n:.1f}%) | "
                    f"{rate:.1f} it/s | elapsed={el:.0f}s | ETA={eta:.0f}s | bs={cur_bs}",
                    flush=True,
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 4:
                cur_bs = max(4, cur_bs // 2)
                oom_fallbacks += 1
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                print(f"  [OOM BACKOFF] {run_tag}: reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise

    elapsed = time.perf_counter() - t0
    return {
        "total_items": total_n,
        "elapsed_sec": elapsed,
        "items_per_sec": total_n / max(elapsed, 1e-9),
        "final_batch_size": cur_bs,
        "oom_fallbacks": oom_fallbacks,
        "records": out_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 01 overnight quantization format drift runner.")
    parser.add_argument("--repo-root", type=str, default=None, help="Override repository root path.")
    parser.add_argument("--batch-size", type=int, default=32, help="Initial batch size (auto-backoff on OOM).")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model slugs (default: all 4 in order).")
    parser.add_argument("--precisions", type=str, default="fp16,int8,nf4", help="Comma-separated precisions: fp16,int8,nf4.")
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    manifest_path = repo_root / "experiments" / "cycle01_manifest.json"
    dataset_path = repo_root / "data" / "cycle01_prompts.json.gz"
    out_dir = repo_root / "results" / "cycle01_colab"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists() or not dataset_path.exists():
        raise RuntimeError(f"Missing manifest or dataset under {repo_root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_sha = sha256_file(dataset_path)
    if ds_sha != manifest["dataset_sha256"]:
        raise RuntimeError(f"Dataset SHA-256 mismatch: got {ds_sha}, expected {manifest['dataset_sha256']}")

    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    prompts = dataset["prompts"]
    sys_prompts = dataset["system_prompts"]
    expected_n = int(manifest["total_prompts_per_run"])
    if len(prompts) != expected_n:
        raise RuntimeError(f"Expected {expected_n} prompts, got {len(prompts)}")

    model_map = {m["slug"]: m for m in manifest["models"]}
    selected_models = (
        [s.strip() for s in args.models.split(",") if s.strip()]
        if args.models
        else list(manifest["execution_order"])
    )
    selected_precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    max_new_tokens = int(manifest["decoding"]["max_new_tokens"])

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Run on Colab GPU runtime.")
    gpu_name = torch.cuda.get_device_name(0)
    needs_bnb = any(p in ("int8", "nf4") for p in selected_precisions)
    if needs_bnb and importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("bitsandbytes is required for int8/nf4. Install via: !pip install -q bitsandbytes accelerate")

    total_runs = len(selected_models) * len(selected_precisions)
    done_runs = 0
    t_all = time.perf_counter()
    print(f"[Cycle 01 Overnight] GPU={gpu_name} | planned_runs={total_runs} | bs={args.batch_size}", flush=True)

    for slug in selected_models:
        if slug not in model_map:
            raise ValueError(f"Unknown model slug: {slug}")
        mspec = model_map[slug]
        model_id = mspec["model_id"]
        pinned_rev = mspec["pinned_revision"]
        trust_rc = bool(mspec.get("trust_remote_code", False))

        for prec in selected_precisions:
            if prec not in ("fp16", "int8", "nf4"):
                raise ValueError(f"Unsupported precision: {prec}")
            run_tag = f"{slug}_{prec}"
            out_path = out_dir / f"{run_tag}.json.gz"

            if out_path.exists():
                try:
                    with gzip.open(out_path, "rt", encoding="utf-8") as f:
                        prev = json.load(f)
                    if prev.get("dataset_sha256") == ds_sha and prev.get("total_items") == expected_n:
                        done_runs += 1
                        print(f"[RESUME {done_runs}/{total_runs}] Skipping completed {run_tag} ({expected_n} items)", flush=True)
                        continue
                except Exception:
                    print(f"[WARN] Corrupted checkpoint {out_path}, re-running {run_tag}...", flush=True)

            gc.collect()
            torch.cuda.empty_cache()

            print(f"\n[RUN {done_runs + 1}/{total_runs}] Loading {model_id} @ {pinned_rev} ({prec})...", flush=True)
            t_load = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=pinned_rev, trust_remote_code=trust_rc)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            template_mode = detect_chat_template_mode(tokenizer, sys_prompts["JSON-EXT"], prompts[0]["prompt_text"])

            if prec == "fp16":
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    revision=pinned_rev,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=trust_rc,
                )
            elif prec == "int8":
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    revision=pinned_rev,
                    quantization_config=bnb_cfg,
                    device_map="auto",
                    trust_remote_code=trust_rc,
                )
            else:
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    revision=pinned_rev,
                    quantization_config=bnb_cfg,
                    device_map="auto",
                    trust_remote_code=trust_rc,
                )

            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            loaded_commit = getattr(model.config, "_commit_hash", None) or pinned_rev
            load_sec = time.perf_counter() - t_load
            print(f"  Loaded in {load_sec:.1f}s | commit={loaded_commit} | template={template_mode}", flush=True)

            res = run_prompts_length_sorted(
                model=model,
                tokenizer=tokenizer,
                torch_mod=torch,
                prompts=prompts,
                sys_prompts=sys_prompts,
                template_mode=template_mode,
                batch_size_init=args.batch_size,
                max_new_tokens=max_new_tokens,
                run_tag=run_tag,
            )

            payload = {
                "schema_version": "1.0",
                "project": "llm-quant-format-drift",
                "cycle": "Cycle 01",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_slug": slug,
                "model_id": model_id,
                "family": mspec["family"],
                "precision": prec,
                "pinned_revision": pinned_rev,
                "hf_commit_hash": loaded_commit,
                "chat_template_mode": template_mode,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "cuda_version": torch.version.cuda,
                "dataset_sha256": ds_sha,
                "do_sample": False,
                "max_new_tokens": max_new_tokens,
                "initial_batch_size": args.batch_size,
                "model_load_sec": load_sec,
                **res,
            }
            tmp_path = out_dir / f"{run_tag}.json.gz.tmp"
            with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
            tmp_path.replace(out_path)

            done_runs += 1
            print(
                f"[SAVED {done_runs}/{total_runs}] {out_path.name} | {res['total_items']} items in {res['elapsed_sec']:.1f}s "
                f"| bs={res['final_batch_size']} | oom={res['oom_fallbacks']} | total_elapsed={time.perf_counter() - t_all:.0f}s",
                flush=True,
            )

            del model
            del tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"\n[Cycle 01 Overnight] ALL {done_runs}/{total_runs} runs completed cleanly in {time.perf_counter() - t_all:.1f}s.",
        flush=True,
    )
    print(
        "[GPU RELEASE REMINDER] All results are saved to Google Drive (results/cycle01_colab/). "
        "Please disconnect the Colab GPU runtime when convenient.",
        flush=True,
    )


if __name__ == "__main__":
    main()
