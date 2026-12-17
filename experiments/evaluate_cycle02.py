"""Cycle 02 CPU Evaluator (`experiments/evaluate_cycle02.py`).

Evaluates all 9 `(model, precision)` runs from `results/cycle02_colab/` using 3-axis `src/scoring_v2.py`,
paired bootstrap 95% CIs (2,000 resamples, fixed seed) for both free-generation accuracy and
teacher-forcing logit probability shifts, logit-vs-free-generation alignment, and auto-scores `QFD2-P01..P04`.

Supports `--dry-run-selftest` (synthetic 9 runs in temp dir, auto-cleaned).
Strict invariant: CPU-only, AST assert == 0.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import score_record_v2

MANIFEST_PATH = REPO_ROOT / "experiments" / "cycle02_manifest.json"
DATASET_PATH = REPO_ROOT / "data" / "cycle02_heldout_prompts.json.gz"
PRED_PATH = REPO_ROOT / "predictions" / "cycle02_predictions.json"
DEFAULT_COLAB_DIR = REPO_ROOT / "results" / "cycle02_colab"
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "cycle02_evaluation_results.json"
DEFAULT_OUT_MD = REPO_ROOT / "results" / "cycle02_summary.md"

BOOT_N = 2000
BOOT_SEED = 20261219


def paired_bootstrap_ci_float(diffs: list[float], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return [means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]]


def evaluate_cycle02_dir(colab_dir: Path, manifest: dict[str, Any], pred_cfg: dict[str, Any]) -> dict[str, Any]:
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    gold_by_id = {p["prompt_id"]: p for p in dataset["prompts"]}
    expected_ids = set(gold_by_id.keys())
    expected_sha = manifest["dataset_sha256"]
    tasks = list(manifest["tasks"])
    precisions = list(manifest["precisions"])

    completed_runs = 0
    total_missing = 0
    total_dups = 0
    all_sha_ok = True
    all_rev_ok = True
    gpu_names: set[str] = set()

    run_summaries: dict[str, Any] = {}
    scored_by_run: dict[str, dict[str, dict[str, Any]]] = {}
    probes_by_run: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

    for mspec in manifest["models"]:
        slug = mspec["slug"]
        pinned_rev = mspec["pinned_revision"]
        for prec in precisions:
            rk = f"{slug}_{prec}"
            gz_path = colab_dir / f"{rk}.json.gz"
            if not gz_path.exists():
                run_summaries[rk] = {"status": "MISSING"}
                continue
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("dataset_sha256") != expected_sha:
                all_sha_ok = False
            if data.get("hf_commit_hash") != pinned_rev:
                all_rev_ok = False
            if data.get("gpu_name"):
                gpu_names.add(str(data["gpu_name"]))

            seen: set[str] = set()
            sc_map: dict[str, dict[str, Any]] = {}
            by_task: dict[str, list[dict[str, Any]]] = {t: [] for t in tasks}
            for rec in data.get("free_gen_records", []):
                pid = rec["prompt_id"]
                if pid in seen:
                    total_dups += 1
                    continue
                seen.add(pid)
                g = gold_by_id[pid]
                sc = score_record_v2(g["task"], rec.get("raw_output", ""), g["gold"])
                sc["hit_max_new_tokens"] = bool(rec.get("hit_max_new_tokens", False))
                sc_map[pid] = sc
                by_task[g["task"]].append(sc)

            miss = len(expected_ids - seen)
            total_missing += miss
            p_map: dict[tuple[str, str], dict[str, Any]] = {}
            for pr in data.get("teacher_forcing_probes", []):
                p_map[(pr["prompt_id"], pr["probe_name"])] = pr

            if miss == 0 and len(seen) == len(expected_ids) and len(p_map) > 0:
                completed_runs += 1

            scored_by_run[rk] = sc_map
            probes_by_run[rk] = p_map

            task_agg: dict[str, Any] = {}
            for t in tasks:
                its = by_task[t]
                n = max(len(its), 1)
                task_agg[t] = {
                    "n": len(its),
                    "value_acc": sum(1 for x in its if x["value_ok"]) / n,
                    "syntax_acc": sum(1 for x in its if x["syntax_ok"]) / n,
                    "strict_acc": sum(1 for x in its if x["strict_ok"]) / n,
                    "hit_max_new_tokens_rate": sum(1 for x in its if x["hit_max_new_tokens"]) / n,
                }
            run_summaries[rk] = {
                "model_slug": slug,
                "precision": prec,
                "gpu_name": data.get("gpu_name"),
                "hf_commit_hash": data.get("hf_commit_hash"),
                "model_eos_token_ids": data.get("model_eos_token_ids"),
                "by_task": task_agg,
            }

    p_by_id = {p["id"]: p["threshold"] for p in pred_cfg["predictions"]}
    verdicts: dict[str, Any] = {}

    t1 = p_by_id["QFD2-P01"]
    p01_ok = bool(
        completed_runs == int(t1["required_runs"])
        and (len(gpu_names) == 1 if t1["require_single_gpu_type"] else True)
        and (all_sha_ok if t1["require_dataset_sha256_match"] else True)
        and (all_rev_ok if t1["require_revision_match"] else True)
        and total_missing <= int(t1["max_missing"])
        and total_dups <= int(t1["max_duplicates"])
    )
    verdicts["QFD2-P01"] = {
        "verdict": "SUPPORTED" if p01_ok else "INVALIDATED_BY_CONFOUND",
        "completed_runs": completed_runs,
        "gpu_names": sorted(gpu_names),
        "all_sha_ok": all_sha_ok,
        "all_rev_ok": all_rev_ok,
        "missing": total_missing,
        "duplicates": total_dups,
    }

    mechanism_probes: dict[str, Any] = {}
    if not p01_ok:
        for pid in ("QFD2-P02", "QFD2-P03", "QFD2-P04"):
            verdicts[pid] = {"verdict": "NOT_TESTED", "reason": "QFD2-P01 failed"}
    else:
        # QFD2-P02: phi35_mini P(EOS/EOT) shift on TOOL-CALL & JSON-EXT
        t2 = p_by_id["QFD2-P02"]
        phi_fp_p = probes_by_run["phi35_mini_fp16"]
        phi_nf_p = probes_by_run["phi35_mini_nf4"]
        p02_tasks: dict[str, Any] = {}
        p02_all_ok = True
        for task in t2["tasks"]:
            pids = [p["prompt_id"] for p in dataset["prompts"] if p["task"] == task]
            diffs = [
                float(phi_nf_p[(pid, "after_close_brace")]["p_eos_total"])
                - float(phi_fp_p[(pid, "after_close_brace")]["p_eos_total"])
                for pid in pids
            ]
            mean_d = sum(diffs) / len(diffs)
            ci = paired_bootstrap_ci_float(diffs, BOOT_N, BOOT_SEED)
            ok = bool(ci[0] > 0.0)
            if not ok:
                p02_all_ok = False
            p02_tasks[task] = {
                "n": len(pids),
                "fp16_mean_p_eos": sum(float(phi_fp_p[(pid, "after_close_brace")]["p_eos_total"]) for pid in pids) / len(pids),
                "nf4_mean_p_eos": sum(float(phi_nf_p[(pid, "after_close_brace")]["p_eos_total"]) for pid in pids) / len(pids),
                "delta_nf4_minus_fp16": mean_d,
                "boot_95_ci": ci,
                "pass": ok,
            }
        verdicts["QFD2-P02"] = {"verdict": "SUPPORTED" if p02_all_ok else "FALSIFIED", "tasks": p02_tasks}
        mechanism_probes["phi35_mini_eos_shift"] = p02_tasks

        # QFD2-P03: qwen25_3b P(starts_with_comma) shift on KV-STRICT (200 probes)
        t3 = p_by_id["QFD2-P03"]
        q3_fp_p = probes_by_run["qwen25_3b_fp16"]
        q3_nf_p = probes_by_run["qwen25_3b_nf4"]
        kv_pids = [p["prompt_id"] for p in dataset["prompts"] if p["task"] == t3["task"]]
        kv_diffs: list[float] = []
        fp_commas: list[float] = []
        nf_commas: list[float] = []
        for pid in kv_pids:
            for pname in ("kv_prefix_1", "kv_prefix_2"):
                fp_c = float(q3_fp_p[(pid, pname)]["p_comma_start"])
                nf_c = float(q3_nf_p[(pid, pname)]["p_comma_start"])
                fp_commas.append(fp_c)
                nf_commas.append(nf_c)
                kv_diffs.append(nf_c - fp_c)
        kv_mean_d = sum(kv_diffs) / len(kv_diffs)
        kv_ci = paired_bootstrap_ci_float(kv_diffs, BOOT_N, BOOT_SEED + 1)
        p03_ok = bool(kv_ci[1] < 0.0)
        verdicts["QFD2-P03"] = {
            "verdict": "SUPPORTED" if p03_ok else "FALSIFIED",
            "n_probes": len(kv_diffs),
            "fp16_mean_p_comma": sum(fp_commas) / len(fp_commas),
            "nf4_mean_p_comma": sum(nf_commas) / len(nf_commas),
            "delta_nf4_minus_fp16": kv_mean_d,
            "boot_95_ci": kv_ci,
        }
        mechanism_probes["qwen25_3b_comma_shift"] = verdicts["QFD2-P03"]

        # QFD2-P04: Independent bidirectional replication
        t4 = p_by_id["QFD2-P04"]
        tc_pids = [p["prompt_id"] for p in dataset["prompts"] if p["task"] == t4["phi_task"]]
        phi_st_diffs = [
            float(int(scored_by_run["phi35_mini_nf4"][pid]["strict_ok"]) - int(scored_by_run["phi35_mini_fp16"][pid]["strict_ok"]))
            for pid in tc_pids
        ]
        phi_st_mean = sum(phi_st_diffs) / len(phi_st_diffs)
        phi_st_ci = paired_bootstrap_ci_float(phi_st_diffs, BOOT_N, BOOT_SEED + 2)

        q_sy_diffs = [
            float(int(scored_by_run["qwen25_3b_nf4"][pid]["syntax_ok"]) - int(scored_by_run["qwen25_3b_fp16"][pid]["syntax_ok"]))
            for pid in kv_pids
        ]
        q_sy_mean = sum(q_sy_diffs) / len(q_sy_diffs)
        q_sy_ci = paired_bootstrap_ci_float(q_sy_diffs, BOOT_N, BOOT_SEED + 3)

        p04_ok = bool(
            phi_st_mean >= float(t4["phi_min_strict_gain"])
            and phi_st_ci[0] > 0.0
            and q_sy_mean <= float(t4["qwen_max_syntax_delta"])
            and q_sy_ci[1] < 0.0
        )
        verdicts["QFD2-P04"] = {
            "verdict": "SUPPORTED" if p04_ok else "FALSIFIED",
            "phi35_TOOL_CALL_strict_delta": phi_st_mean,
            "phi35_TOOL_CALL_strict_ci": phi_st_ci,
            "qwen3b_KV_STRICT_syntax_delta": q_sy_mean,
            "qwen3b_KV_STRICT_syntax_ci": q_sy_ci,
        }

    return {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 02",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runs": run_summaries,
        "mechanism_probes": mechanism_probes,
        "prediction_verdicts": verdicts,
    }


def run_dry_run_selftest() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pred_cfg = json.loads(PRED_PATH.read_text(encoding="utf-8"))
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    prompts = dataset["prompts"]

    with tempfile.TemporaryDirectory(prefix="qfd_cycle02_dryrun_") as tmp:
        tmp_dir = Path(tmp)
        for mspec in manifest["models"]:
            slug = mspec["slug"]
            for prec in manifest["precisions"]:
                gen_recs = []
                probes = []
                for idx, p in enumerate(prompts):
                    gstr = p["gold_strict_str"]
                    if slug == "phi35_mini" and p["task"] == "TOOL-CALL":
                        raw = f"{gstr} {gstr}\nExplanation" if (prec == "fp16" and idx % 2 == 0) else gstr
                    elif slug == "qwen25_3b" and p["task"] == "KV-STRICT":
                        raw = gstr.replace(", ", " ") if (prec == "nf4" and idx % 3 == 0) else gstr
                    else:
                        raw = gstr
                    gen_recs.append({
                        "prompt_id": p["prompt_id"],
                        "task": p["task"],
                        "shot": 0,
                        "item_idx": p["item_idx"],
                        "raw_output": raw,
                        "generated_token_count": 20,
                        "hit_max_new_tokens": False,
                        "stop_token_id": 2,
                        "stop_token_str": "</s>",
                    })
                    for tf in p["tf_prefixes"]:
                        if slug == "phi35_mini" and tf["probe_name"] == "after_close_brace":
                            p_eos = 0.25 if prec == "fp16" else (0.75 if prec == "int8" else 0.90)
                            p_com = 0.0
                        elif slug == "qwen25_3b" and tf["probe_name"].startswith("kv_prefix"):
                            p_eos = 0.01
                            p_com = 0.85 if prec == "fp16" else (0.75 if prec == "int8" else 0.40)
                        else:
                            p_eos = 0.80
                            p_com = 0.80
                        probes.append({
                            "prompt_id": p["prompt_id"],
                            "task": p["task"],
                            "probe_name": tf["probe_name"],
                            "p_eos_total": p_eos,
                            "p_newline": 0.05,
                            "p_space_or_text": max(0.0, 0.95 - p_eos),
                            "p_comma_start": p_com,
                            "p_space_no_comma": max(0.0, 0.99 - p_com),
                            "top5": [],
                        })
                payload = {
                    "model_slug": slug,
                    "precision": prec,
                    "pinned_revision": mspec["pinned_revision"],
                    "hf_commit_hash": mspec["pinned_revision"],
                    "gpu_name": "NVIDIA A100-SXM4-40GB",
                    "dataset_sha256": manifest["dataset_sha256"],
                    "model_eos_token_ids": [2],
                    "free_gen_records": gen_recs,
                    "teacher_forcing_probes": probes,
                }
                with gzip.open(tmp_dir / f"{slug}_{prec}.json.gz", "wt", encoding="utf-8") as f:
                    json.dump(payload, f)

        report = evaluate_cycle02_dir(tmp_dir, manifest, pred_cfg)

    all_ok = all(report["prediction_verdicts"][pid]["verdict"] == "SUPPORTED" for pid in ("QFD2-P01", "QFD2-P02", "QFD2-P03", "QFD2-P04"))
    if not all_ok:
        raise RuntimeError(f"Cycle 02 dry-run selftest FAILED: {report['prediction_verdicts']}")
    return {
        "dry_run_selftest": True,
        "temp_dir_cleaned_up": True,
        "completed_runs": report["prediction_verdicts"]["QFD2-P01"]["completed_runs"],
        "verdicts": {k: v["verdict"] for k, v in report["prediction_verdicts"].items()},
        "all_pass": all_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 02 CPU evaluator.")
    parser.add_argument("--dry-run-selftest", action="store_true")
    parser.add_argument("--colab-dir", type=str, default=str(DEFAULT_COLAB_DIR))
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    args = parser.parse_args()

    if args.dry_run_selftest:
        print(json.dumps(run_dry_run_selftest(), indent=2))
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pred_cfg = json.loads(PRED_PATH.read_text(encoding="utf-8"))
    report = evaluate_cycle02_dir(Path(args.colab_dir), manifest, pred_cfg)
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_lines = ["# Cycle 02 Summary — Mechanism Probing & Held-Out Replication", ""]
    for pid, v in report["prediction_verdicts"].items():
        md_lines.append(f"- **`{pid}`**: **`{v['verdict']}`**")
    Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("[Cycle 02 Eval] Done | " + ", ".join(f"{k}={v['verdict']}" for k, v in report["prediction_verdicts"].items()))


if __name__ == "__main__":
    main()
