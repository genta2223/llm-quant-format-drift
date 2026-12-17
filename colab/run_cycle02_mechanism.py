"""Cycle 02 Colab GPU Runner: Held-Out Free Generation + Teacher-Forcing Matched-Prefix Logit Probes
(`colab/run_cycle02_mechanism.py`).

For each of 9 `(model, precision)` runs (`{phi35_mini, qwen25_3b, smollm2_1p7b} x {fp16, int8, nf4}`):
  (A) Held-out Free Generation (400 K=0 prompts, do_sample=False, max_new_tokens=96):
      Records raw_output, generated_token_count, hit_max_new_tokens, stop_token_id,
      stop_token_str, and model_eos_token_ids.
  (B) Teacher-Forcing Matched-Prefix Logit Probing (float32 softmax over full vocab):
      - JSON-EXT / JSON-EXT-PARAPHRASE / TOOL-CALL (after closing brace `}`):
        p_eos_total, p_newline, p_space_or_text, top5 next tokens.
      - KV-STRICT / KV-STRICT-PARAPHRASE (kv_prefix_1 and kv_prefix_2):
        p_comma_start, p_space_no_comma, p_eos_total, top5 next tokens.

Per-run atomic checkpoint save & resume in `results/cycle02_colab/`, automatic OOM backoff,
explicit gc.collect() + torch.cuda.empty_cache().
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


def build_vocab_token_groups(tokenizer: Any, model: Any) -> dict[str, list[int]]:
    eos_set: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_set.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_set.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, list):
            eos_set.update(int(x) for x in gen_eos)
        else:
            eos_set.add(int(gen_eos))
    for special in ("<|end|>", "<|im_end|>", "<|eot_id|>", "</s>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            eos_set.add(tid)

    vocab_size = int(getattr(model.config, "vocab_size", len(tokenizer)))
    newline_ids: list[int] = []
    comma_start_ids: list[int] = []
    space_no_comma_ids: list[int] = []

    for tid in range(min(vocab_size, len(tokenizer))):
        if tid in eos_set:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if not s:
            continue
        if s.startswith("\n") or s.startswith("\r"):
            newline_ids.append(tid)
        if s.startswith(","):
            comma_start_ids.append(tid)
        elif (s.startswith(" ") or s.startswith("\t")) and ("," not in s):
            space_no_comma_ids.append(tid)

    return {
        "eos_ids": sorted(eos_set),
        "newline_ids": newline_ids,
        "comma_start_ids": comma_start_ids,
        "space_no_comma_ids": space_no_comma_ids,
    }


def run_free_generation(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[dict[str, Any]],
    sys_prompts: dict[str, str],
    template_mode: str,
    eos_ids: list[int],
    batch_size_init: int,
    max_new_tokens: int,
    run_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eos_set = set(eos_ids)
    rendered = [render_chat_prompt(tokenizer, sys_prompts[p["task"]], p["prompt_text"], template_mode) for p in prompts]
    records: list[dict[str, Any]] = [
        {"prompt_id": p["prompt_id"], "task": p["task"], "shot": int(p["shot"]), "item_idx": int(p["item_idx"])}
        for p in prompts
    ]
    total_n = len(rendered)
    order = sorted(range(total_n), key=lambda i: len(rendered[i]))
    cur_bs = batch_size_init
    oom_fallbacks = 0
    pos = 0

    while pos < total_n:
        b_idx = order[pos : pos + cur_bs]
        b_txt = [rendered[i] for i in b_idx]
        try:
            enc = tokenizer(b_txt, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            prompt_len = int(enc["input_ids"].shape[1])
            attn_lens = enc["attention_mask"].sum(dim=1).tolist()

            with torch_mod.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                )

            gen_only = gen[:, prompt_len:]
            decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

            for bi, raw_out in enumerate(decoded):
                orig_i = b_idx[bi]
                g_ids = gen_only[bi].tolist()
                # Count tokens up to first EOS or pad
                gen_cnt = 0
                stop_id = None
                for tid in g_ids:
                    if tid == tokenizer.pad_token_id and tid not in eos_set:
                        break
                    gen_cnt += 1
                    if tid in eos_set:
                        stop_id = int(tid)
                        break
                hit_max = (stop_id is None) and (gen_cnt >= max_new_tokens)
                stop_str = tokenizer.decode([stop_id], skip_special_tokens=False) if stop_id is not None else ""
                records[orig_i].update({
                    "raw_output": raw_out,
                    "input_tokens": int(attn_lens[bi]),
                    "generated_token_count": int(gen_cnt),
                    "hit_max_new_tokens": bool(hit_max),
                    "stop_token_id": stop_id,
                    "stop_token_str": stop_str,
                })
            pos += len(b_txt)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 4:
                cur_bs = max(4, cur_bs // 2)
                oom_fallbacks += 1
                torch_mod.cuda.empty_cache()
                print(f"  [OOM GEN] {run_tag}: bs -> {cur_bs}", flush=True)
                continue
            raise

    elapsed = time.perf_counter() - t0
    print(f"  [{run_tag} GEN] {total_n} items in {elapsed:.1f}s (bs={cur_bs}, oom={oom_fallbacks})", flush=True)
    return {"elapsed_sec": elapsed, "final_batch_size": cur_bs, "oom_fallbacks": oom_fallbacks, "records": records}


def run_teacher_forcing_probes(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[dict[str, Any]],
    sys_prompts: dict[str, str],
    template_mode: str,
    vocab_groups: dict[str, list[int]],
    batch_size_init: int,
    run_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    probe_items: list[dict[str, Any]] = []
    probe_texts: list[str] = []

    for p in prompts:
        base_chat = render_chat_prompt(tokenizer, sys_prompts[p["task"]], p["prompt_text"], template_mode)
        for tf in p["tf_prefixes"]:
            probe_texts.append(base_chat + tf["prefix"])
            probe_items.append({
                "prompt_id": p["prompt_id"],
                "task": p["task"],
                "probe_name": tf["probe_name"],
            })

    total_n = len(probe_texts)
    order = sorted(range(total_n), key=lambda i: len(probe_texts[i]))
    cur_bs = batch_size_init
    oom_fallbacks = 0
    pos = 0

    eos_t = torch_mod.tensor(vocab_groups["eos_ids"], dtype=torch_mod.long, device=model.device)
    nl_t = torch_mod.tensor(vocab_groups["newline_ids"], dtype=torch_mod.long, device=model.device)
    comma_t = torch_mod.tensor(vocab_groups["comma_start_ids"], dtype=torch_mod.long, device=model.device)
    space_t = torch_mod.tensor(vocab_groups["space_no_comma_ids"], dtype=torch_mod.long, device=model.device)

    while pos < total_n:
        b_idx = order[pos : pos + cur_bs]
        b_txt = [probe_texts[i] for i in b_idx]
        try:
            enc = tokenizer(b_txt, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch_mod.no_grad():
                out = model(**enc)
                # Left padding guarantees the final sequence position -1 is the last real token
                last_logits = out.logits[:, -1, :].float()
                probs = torch_mod.softmax(last_logits, dim=-1)

                p_eos = probs.index_select(1, eos_t).sum(dim=1).tolist()
                p_nl = probs.index_select(1, nl_t).sum(dim=1).tolist() if len(nl_t) > 0 else [0.0] * len(b_idx)
                p_comma = probs.index_select(1, comma_t).sum(dim=1).tolist() if len(comma_t) > 0 else [0.0] * len(b_idx)
                p_space = probs.index_select(1, space_t).sum(dim=1).tolist() if len(space_t) > 0 else [0.0] * len(b_idx)
                top_vals, top_ids = torch_mod.topk(probs, k=5, dim=-1)
                top_vals_l = top_vals.tolist()
                top_ids_l = top_ids.tolist()

            for bi in range(len(b_idx)):
                orig_i = b_idx[bi]
                pe = float(p_eos[bi])
                pnl = float(p_nl[bi])
                top5 = [
                    {
                        "id": int(tid),
                        "str": tokenizer.decode([int(tid)], skip_special_tokens=False),
                        "prob": float(pv),
                    }
                    for tid, pv in zip(top_ids_l[bi], top_vals_l[bi])
                ]
                probe_items[orig_i].update({
                    "p_eos_total": pe,
                    "p_newline": pnl,
                    "p_space_or_text": max(0.0, 1.0 - pe - pnl),
                    "p_comma_start": float(p_comma[bi]),
                    "p_space_no_comma": float(p_space[bi]),
                    "top5": top5,
                })
            pos += len(b_txt)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 4:
                cur_bs = max(4, cur_bs // 2)
                oom_fallbacks += 1
                torch_mod.cuda.empty_cache()
                print(f"  [OOM TF] {run_tag}: bs -> {cur_bs}", flush=True)
                continue
            raise

    elapsed = time.perf_counter() - t0
    print(f"  [{run_tag} TF-LOGITS] {total_n} probes in {elapsed:.1f}s (bs={cur_bs}, oom={oom_fallbacks})", flush=True)
    return {"elapsed_sec": elapsed, "total_probes": total_n, "oom_fallbacks": oom_fallbacks, "probes": probe_items}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 02 held-out generation + teacher-forcing logit runner.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--precisions", type=str, default="fp16,int8,nf4")
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    manifest_path = repo_root / "experiments" / "cycle02_manifest.json"
    dataset_path = repo_root / "data" / "cycle02_heldout_prompts.json.gz"
    out_dir = repo_root / "results" / "cycle02_colab"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_sha = sha256_file(dataset_path)
    if ds_sha != manifest["dataset_sha256"]:
        raise RuntimeError(f"Dataset SHA-256 mismatch: {ds_sha} != {manifest['dataset_sha256']}")

    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    prompts = dataset["prompts"]
    sys_prompts = dataset["system_prompts"]
    expected_n = int(manifest["total_prompts_per_run"])
    max_new_tokens = int(manifest["decoding"]["max_new_tokens"])

    model_map = {m["slug"]: m for m in manifest["models"]}
    selected_models = [s.strip() for s in args.models.split(",") if s.strip()] if args.models else list(manifest["execution_order"])
    selected_precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")
    gpu_name = torch.cuda.get_device_name(0)
    if any(p in ("int8", "nf4") for p in selected_precisions) and importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("bitsandbytes required. Install via: !pip install -q bitsandbytes accelerate")

    total_runs = len(selected_models) * len(selected_precisions)
    done_runs = 0
    t_all = time.perf_counter()

    for slug in selected_models:
        mspec = model_map[slug]
        model_id = mspec["model_id"]
        pinned_rev = mspec["pinned_revision"]
        trust_rc = bool(mspec.get("trust_remote_code", False))

        for prec in selected_precisions:
            run_tag = f"{slug}_{prec}"
            out_path = out_dir / f"{run_tag}.json.gz"
            if out_path.exists():
                try:
                    with gzip.open(out_path, "rt", encoding="utf-8") as f:
                        prev = json.load(f)
                    if prev.get("dataset_sha256") == ds_sha and len(prev.get("free_gen_records", [])) == expected_n and prev.get("teacher_forcing_probes"):
                        done_runs += 1
                        print(f"[RESUME {done_runs}/{total_runs}] Skipping completed {run_tag}", flush=True)
                        continue
                except Exception:
                    pass

            gc.collect()
            torch.cuda.empty_cache()
            print(f"\n[RUN {done_runs + 1}/{total_runs}] {model_id} @ {pinned_rev} ({prec}) on {gpu_name}...", flush=True)
            t_load = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=pinned_rev, trust_remote_code=trust_rc)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            template_mode = detect_chat_template_mode(tokenizer, sys_prompts["JSON-EXT"], prompts[0]["prompt_text"])

            if prec == "fp16":
                model = AutoModelForCausalLM.from_pretrained(model_id, revision=pinned_rev, torch_dtype=torch.float16, device_map="auto", trust_remote_code=trust_rc)
            elif prec == "int8":
                from transformers import BitsAndBytesConfig
                model = AutoModelForCausalLM.from_pretrained(model_id, revision=pinned_rev, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto", trust_remote_code=trust_rc)
            else:
                from transformers import BitsAndBytesConfig
                bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
                model = AutoModelForCausalLM.from_pretrained(model_id, revision=pinned_rev, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=trust_rc)

            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            loaded_commit = getattr(model.config, "_commit_hash", None) or pinned_rev
            vocab_groups = build_vocab_token_groups(tokenizer, model)
            print(f"  Loaded in {time.perf_counter() - t_load:.1f}s | eos_ids={vocab_groups['eos_ids']} | comma_toks={len(vocab_groups['comma_start_ids'])}", flush=True)

            gen_res = run_free_generation(
                model=model,
                tokenizer=tokenizer,
                torch_mod=torch,
                prompts=prompts,
                sys_prompts=sys_prompts,
                template_mode=template_mode,
                eos_ids=vocab_groups["eos_ids"],
                batch_size_init=args.batch_size,
                max_new_tokens=max_new_tokens,
                run_tag=run_tag,
            )
            tf_res = run_teacher_forcing_probes(
                model=model,
                tokenizer=tokenizer,
                torch_mod=torch,
                prompts=prompts,
                sys_prompts=sys_prompts,
                template_mode=template_mode,
                vocab_groups=vocab_groups,
                batch_size_init=args.batch_size,
                run_tag=run_tag,
            )

            payload = {
                "schema_version": "1.0",
                "project": "llm-quant-format-drift",
                "cycle": "Cycle 02",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_slug": slug,
                "model_id": model_id,
                "family": mspec["family"],
                "precision": prec,
                "pinned_revision": pinned_rev,
                "hf_commit_hash": loaded_commit,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "cuda_version": torch.version.cuda,
                "dataset_sha256": ds_sha,
                "model_eos_token_ids": vocab_groups["eos_ids"],
                "vocab_group_sizes": {k: len(v) for k, v in vocab_groups.items()},
                "free_gen_elapsed_sec": gen_res["elapsed_sec"],
                "tf_elapsed_sec": tf_res["elapsed_sec"],
                "free_gen_records": gen_res["records"],
                "teacher_forcing_probes": tf_res["probes"],
            }
            tmp_p = out_dir / f"{run_tag}.json.gz.tmp"
            with gzip.open(tmp_p, "wt", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
            tmp_p.replace(out_path)

            done_runs += 1
            print(f"[SAVED {done_runs}/{total_runs}] {out_path.name} | total_elapsed={time.perf_counter() - t_all:.0f}s", flush=True)
            del model
            del tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n[Cycle 02 Mechanism] ALL {done_runs}/{total_runs} runs completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
