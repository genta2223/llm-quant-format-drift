"""Cycle 03 Colab GPU Runner: Stop-Config Causal Factorial (Exp A) + Boundary-vs-Control Logits & FP4 (Exp B)
(`colab/run_cycle03_causal.py`).

Executes the 14 locked runs in `experiments/cycle03_manifest.json`:
  - Exp A (`phi35_mini`, 2x4 factorial): `{fp16, int8, nf4, fp4} x {legacy_eos, proper_eos}` (8 runs)
  - Exp B (`qwen25_3b`, `qwen25_7b`): `{fp16, nf4, fp4} x {proper_eos}` (6 runs)

Loads each `(model_slug, precision)` pair at most ONCE, running all pending `eos_mode` runs for that
loaded model before freeing VRAM. Per-run atomic checkpoint save & resume in `results/cycle03_colab/`.
Automatic OOM batch-size backoff, explicit `gc.collect()` + `torch.cuda.empty_cache()`.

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


def build_vocab_token_groups(
    tokenizer: Any,
    model: Any,
    control_strings: list[str],
) -> dict[str, Any]:
    legacy_eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            legacy_eos_ids = [int(x) for x in tokenizer.eos_token_id]
        else:
            legacy_eos_ids = [int(tokenizer.eos_token_id)]

    eos_set: set[int] = set(legacy_eos_ids)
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
    ctrl_prefix_ids: dict[str, list[int]] = {s: [] for s in control_strings}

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
        for target_s in control_strings:
            if target_s.startswith(s) or s.startswith(target_s):
                ctrl_prefix_ids[target_s].append(tid)

    ctrl_first_tok_id: dict[str, int] = {}
    for target_s in control_strings:
        ids = tokenizer.encode(target_s, add_special_tokens=False)
        ctrl_first_tok_id[target_s] = int(ids[0]) if ids else -1
        if ids and int(ids[0]) not in ctrl_prefix_ids[target_s]:
            ctrl_prefix_ids[target_s].append(int(ids[0]))

    return {
        "legacy_eos_ids": sorted(set(legacy_eos_ids)),
        "proper_eos_ids": sorted(eos_set),
        "newline_ids": newline_ids,
        "comma_start_ids": comma_start_ids,
        "space_no_comma_ids": space_no_comma_ids,
        "ctrl_prefix_ids": ctrl_prefix_ids,
        "ctrl_first_tok_id": ctrl_first_tok_id,
    }


def run_free_generation(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[dict[str, Any]],
    sys_prompts: dict[str, str],
    template_mode: str,
    used_eos_ids: list[int],
    batch_size_init: int,
    max_new_tokens: int,
    run_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eos_set = set(used_eos_ids)
    rendered = [render_chat_prompt(tokenizer, sys_prompts[p["task"]], p["prompt_text"], template_mode) for p in prompts]
    records: list[dict[str, Any]] = [
        {"prompt_id": p["prompt_id"], "task": p["task"], "shot": int(p["shot"]), "item_idx": int(p["item_idx"])}
        for p in prompts
    ]
    total_n = len(rendered)
    order = sorted(range(total_n), key=lambda i: len(rendered[i]))
    cur_bs = batch_size_init
    pos = 0

    while pos < total_n:
        batch_indices = order[pos : pos + cur_bs]
        batch_texts = [rendered[i] for i in batch_indices]
        try:
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)
            in_len = int(input_ids.shape[1])

            with torch_mod.inference_mode():
                gen_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=used_eos_ids if len(used_eos_ids) > 1 else used_eos_ids[0],
                )

            gen_tokens = gen_out[:, in_len:].detach().cpu().tolist()
            for idx_in_batch, tok_seq in enumerate(gen_tokens):
                orig_idx = batch_indices[idx_in_batch]
                stop_pos = None
                stop_tid = None
                for k_i, tid in enumerate(tok_seq):
                    if int(tid) in eos_set:
                        stop_pos = k_i
                        stop_tid = int(tid)
                        break
                if stop_pos is not None:
                    trimmed = tok_seq[:stop_pos]
                    hit_max = False
                    stop_str = tokenizer.decode([stop_tid], skip_special_tokens=False)
                else:
                    trimmed = tok_seq
                    hit_max = len(tok_seq) >= max_new_tokens
                    stop_str = None
                decoded = tokenizer.decode(trimmed, skip_special_tokens=True)
                records[orig_idx].update(
                    {
                        "raw_output": decoded,
                        "generated_token_count": len(trimmed),
                        "hit_max_new_tokens": bool(hit_max),
                        "stop_token_id": stop_tid,
                        "stop_token_str": stop_str,
                    }
                )
            pos += len(batch_indices)
            del enc, input_ids, attention_mask, gen_out
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                print(f"[{run_tag}] OOM in free-gen; backing off batch_size -> {cur_bs}")
                gc.collect()
                torch_mod.cuda.empty_cache()
            else:
                raise

    elapsed = round(time.perf_counter() - t0, 2)
    return {"records": records, "elapsed_sec": elapsed, "final_batch_size": cur_bs}


def run_teacher_forcing_probes(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[dict[str, Any]],
    sys_prompts: dict[str, str],
    template_mode: str,
    vocab_groups: dict[str, Any],
    batch_size_init: int,
    run_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    probe_jobs: list[dict[str, Any]] = []
    for p in prompts:
        base_prompt = render_chat_prompt(tokenizer, sys_prompts[p["task"]], p["prompt_text"], template_mode)
        for tf in p["tf_prefixes"]:
            probe_jobs.append(
                {
                    "prompt_id": p["prompt_id"],
                    "task": p["task"],
                    "item_idx": int(p["item_idx"]),
                    "probe_name": tf["probe_name"],
                    "kind": tf["kind"],
                    "target_kind": tf["target_kind"],
                    "expected_next_str": tf["expected_next_str"],
                    "full_text": base_prompt + tf["prefix"],
                }
            )

    eos_t = torch_mod.tensor(vocab_groups["proper_eos_ids"], dtype=torch_mod.long)
    nl_t = torch_mod.tensor(vocab_groups["newline_ids"], dtype=torch_mod.long)
    comma_t = torch_mod.tensor(vocab_groups["comma_start_ids"], dtype=torch_mod.long)
    space_t = torch_mod.tensor(vocab_groups["space_no_comma_ids"], dtype=torch_mod.long)
    ctrl_tensors = {
        s: torch_mod.tensor(ids, dtype=torch_mod.long)
        for s, ids in vocab_groups["ctrl_prefix_ids"].items()
    }

    total_n = len(probe_jobs)
    order = sorted(range(total_n), key=lambda i: len(probe_jobs[i]["full_text"]))
    results: list[dict[str, Any]] = [{} for _ in range(total_n)]
    cur_bs = batch_size_init
    pos = 0

    while pos < total_n:
        batch_indices = order[pos : pos + cur_bs]
        batch_texts = [probe_jobs[i]["full_text"] for i in batch_indices]
        try:
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)

            with torch_mod.inference_mode():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                # Left-padded batches -> last column is always the final prefix token
                last_logits = out.logits[:, -1, :].float()
                probs = torch_mod.softmax(last_logits, dim=-1).detach().cpu()

            for b_i, orig_idx in enumerate(batch_indices):
                job = probe_jobs[orig_idx]
                p_vec = probs[b_i]
                p_eos = float(p_vec[eos_t].sum().item()) if len(eos_t) > 0 else 0.0
                p_nl = float(p_vec[nl_t].sum().item()) if len(nl_t) > 0 else 0.0
                p_comma = float(p_vec[comma_t].sum().item()) if len(comma_t) > 0 else 0.0
                p_space = float(p_vec[space_t].sum().item()) if len(space_t) > 0 else 0.0

                t_kind = job["target_kind"]
                if t_kind == "eos":
                    p_target = p_eos
                    p_first_tok = None
                elif t_kind == "comma":
                    p_target = p_comma
                    p_first_tok = None
                elif t_kind == "next_str":
                    exp_s = job["expected_next_str"]
                    ct = ctrl_tensors[exp_s]
                    p_target = float(p_vec[ct].sum().item()) if len(ct) > 0 else 0.0
                    ft_id = vocab_groups["ctrl_first_tok_id"][exp_s]
                    p_first_tok = float(p_vec[ft_id].item()) if 0 <= ft_id < p_vec.shape[0] else 0.0
                else:
                    raise ValueError(f"Unsupported target_kind: {t_kind}")

                top_vals, top_ids = torch_mod.topk(p_vec, k=5)
                top5 = [
                    {
                        "token_id": int(tid),
                        "token_str": tokenizer.decode([int(tid)], skip_special_tokens=False),
                        "prob": round(float(val), 6),
                    }
                    for val, tid in zip(top_vals.tolist(), top_ids.tolist())
                ]

                results[orig_idx] = {
                    "prompt_id": job["prompt_id"],
                    "task": job["task"],
                    "item_idx": job["item_idx"],
                    "probe_name": job["probe_name"],
                    "kind": job["kind"],
                    "target_kind": t_kind,
                    "expected_next_str": job["expected_next_str"],
                    "p_target": round(p_target, 6),
                    "p_first_tok": round(p_first_tok, 6) if p_first_tok is not None else None,
                    "p_eos_total": round(p_eos, 6),
                    "p_newline": round(p_nl, 6),
                    "p_comma_start": round(p_comma, 6),
                    "p_space_no_comma": round(p_space, 6),
                    "top5": top5,
                }

            pos += len(batch_indices)
            del enc, input_ids, attention_mask, out, last_logits, probs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                print(f"[{run_tag}] OOM in TF-probe; backing off batch_size -> {cur_bs}")
                gc.collect()
                torch_mod.cuda.empty_cache()
            else:
                raise

    elapsed = round(time.perf_counter() - t0, 2)
    return {"probes": results, "elapsed_sec": elapsed, "final_batch_size": cur_bs}


def load_model_and_tokenizer(
    model_id: str,
    revision: str,
    precision: str,
    torch_mod: Any,
    transformers_mod: Any,
) -> tuple[Any, Any]:
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "device_map": "auto",
    }
    if precision == "fp16":
        load_kwargs["torch_dtype"] = torch_mod.float16
    elif precision == "int8":
        load_kwargs["quantization_config"] = transformers_mod.BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "nf4":
        load_kwargs["quantization_config"] = transformers_mod.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.float16,
        )
    elif precision == "fp4":
        load_kwargs["quantization_config"] = transformers_mod.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.float16,
        )
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model = transformers_mod.AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


def atomic_write_gz_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with gzip.GzipFile(filename=str(tmp_path), mode="wb", mtime=0) as gz:
        gz.write(raw_bytes)
    tmp_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 03 Colab GPU Runner")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--only-run", type=str, default=None, help="Optional single run_id filter")
    parser.add_argument("--force", action="store_true", help="Re-run even if output exists")
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    manifest_path = repo_root / "experiments" / "cycle03_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    dataset_path = repo_root / manifest["dataset_path"]
    actual_sha = sha256_file(dataset_path)
    if actual_sha != manifest["dataset_sha256"]:
        raise RuntimeError(f"Dataset SHA-256 mismatch: {actual_sha} != {manifest['dataset_sha256']}")

    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        ds = json.load(f)
    prompts = ds["prompts"]
    sys_prompts = ds["system_prompts"]
    control_strings = sorted(
        {
            tf["expected_next_str"]
            for p in prompts
            for tf in p["tf_prefixes"]
            if tf["target_kind"] == "next_str" and tf["expected_next_str"]
        }
    )

    out_dir = repo_root / "results" / "cycle03_colab"
    out_dir.mkdir(parents=True, exist_ok=True)

    for dep in ("torch", "transformers", "bitsandbytes", "accelerate"):
        if importlib.util.find_spec(dep) is None:
            raise RuntimeError(f"Missing required GPU dependency: {dep}")

    import torch  # type: ignore
    import transformers  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Cycle 03 inference.")

    gpu_name = torch.cuda.get_device_name(0)
    models_by_slug = {m["slug"]: m for m in manifest["models"]}
    max_new_tokens = int(manifest["decoding"]["max_new_tokens"])

    # Group runs by (model_slug, precision) so each loaded model serves both eos_modes
    grouped: list[tuple[tuple[str, str], list[dict[str, Any]]]] = []
    seen_keys: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in manifest["runs"]:
        if args.only_run and run["run_id"] != args.only_run:
            continue
        key = (run["model_slug"], run["precision"])
        if key not in seen_keys:
            seen_keys[key] = []
            grouped.append((key, seen_keys[key]))
        seen_keys[key].append(run)

    for (model_slug, precision), run_list in grouped:
        pending = []
        for run in run_list:
            out_path = out_dir / f"{run['run_id']}.json.gz"
            if out_path.exists() and not args.force:
                print(f"[SKIP] {run['run_id']} already exists at {out_path}")
            else:
                pending.append(run)
        if not pending:
            continue

        m_info = models_by_slug[model_slug]
        print(f"\n=== Loading {model_slug} ({precision}) @ {m_info['pinned_revision'][:12]} ===")
        t_load = time.perf_counter()
        model, tokenizer = load_model_and_tokenizer(
            m_info["model_id"],
            m_info["pinned_revision"],
            precision,
            torch,
            transformers,
        )
        print(f"Loaded in {time.perf_counter() - t_load:.1f}s on {gpu_name}")

        sample_p = prompts[0]
        template_mode = detect_chat_template_mode(tokenizer, sys_prompts[sample_p["task"]], sample_p["prompt_text"])
        vocab_groups = build_vocab_token_groups(tokenizer, model, control_strings)

        for run in pending:
            run_id = run["run_id"]
            eos_mode = run["eos_mode"]
            if eos_mode == "legacy_eos":
                used_eos_ids = vocab_groups["legacy_eos_ids"]
            elif eos_mode == "proper_eos":
                used_eos_ids = vocab_groups["proper_eos_ids"]
            else:
                raise ValueError(f"Unsupported eos_mode: {eos_mode}")

            print(f"  -> Running {run_id} (eos_mode={eos_mode}, used_eos={used_eos_ids}, tf={run['run_tf_probes']})")
            fg = run_free_generation(
                model=model,
                tokenizer=tokenizer,
                torch_mod=torch,
                prompts=prompts,
                sys_prompts=sys_prompts,
                template_mode=template_mode,
                used_eos_ids=used_eos_ids,
                batch_size_init=args.batch_size,
                max_new_tokens=max_new_tokens,
                run_tag=run_id,
            )

            tf_probes: list[dict[str, Any]] = []
            tf_elapsed = 0.0
            if run["run_tf_probes"]:
                tf_res = run_teacher_forcing_probes(
                    model=model,
                    tokenizer=tokenizer,
                    torch_mod=torch,
                    prompts=prompts,
                    sys_prompts=sys_prompts,
                    template_mode=template_mode,
                    vocab_groups=vocab_groups,
                    batch_size_init=args.batch_size,
                    run_tag=run_id,
                )
                tf_probes = tf_res["probes"]
                tf_elapsed = tf_res["elapsed_sec"]

            payload = {
                "schema_version": "1.0",
                "project": "llm-quant-format-drift",
                "cycle": "Cycle 03",
                "run_id": run_id,
                "experiment": run["experiment"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_slug": model_slug,
                "model_id": m_info["model_id"],
                "family": m_info["family"],
                "precision": precision,
                "eos_mode": eos_mode,
                "used_eos_token_ids": used_eos_ids,
                "legacy_eos_token_ids": vocab_groups["legacy_eos_ids"],
                "proper_eos_token_ids": vocab_groups["proper_eos_ids"],
                "pinned_revision": m_info["pinned_revision"],
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "cuda_version": torch.version.cuda,
                "template_mode": template_mode,
                "dataset_sha256": actual_sha,
                "free_gen_elapsed_sec": fg["elapsed_sec"],
                "tf_elapsed_sec": tf_elapsed,
                "free_gen_records": fg["records"],
                "teacher_forcing_probes": tf_probes,
            }

            out_path = out_dir / f"{run_id}.json.gz"
            atomic_write_gz_json(out_path, payload)
            print(
                f"  [SAVED] {out_path.name} (fg={fg['elapsed_sec']}s, tf={tf_elapsed}s, "
                f"n_fg={len(fg['records'])}, n_tf={len(tf_probes)})"
            )

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    print("\nCycle 03 Colab GPU Runner complete.")


if __name__ == "__main__":
    main()
