"""Cycle 01 CPU Single-Source Evaluator (`experiments/evaluate_cycle01.py`).

Reads all 12 `(model, precision)` `.json.gz` runs (7,200 inference records) from `results/cycle01_colab/`,
verifies integrity against `experiments/cycle01_manifest.json` and `data/cycle01_prompts.json.gz`,
scores every record with `src/scoring.py`, computes Model x Precision x Task x Shot matrices,
format violation breakdowns, top prefix patterns, and auto-scores `QFD-P01..P04`.

Outputs:
  - `results/cycle01_evaluation_results.json`
  - `results/cycle01_summary.md`

Supports `--dry-run-selftest` (generates 7,200 synthetic dummy records in a temp dir, verifies PASS, cleans up).
Strict invariant: AST assert == 0, CPU-only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring import score_record, summarize_prefix_patterns

MANIFEST_PATH = REPO_ROOT / "experiments" / "cycle01_manifest.json"
DATASET_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"
PRED_PATH = REPO_ROOT / "predictions" / "cycle01_predictions.json"
DEFAULT_COLAB_DIR = REPO_ROOT / "results" / "cycle01_colab"
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "cycle01_evaluation_results.json"
DEFAULT_OUT_MD = REPO_ROOT / "results" / "cycle01_summary.md"


def evaluate_directory(colab_dir: Path, manifest: dict[str, Any], pred_cfg: dict[str, Any]) -> dict[str, Any]:
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    gold_by_id = {p["prompt_id"]: p for p in dataset["prompts"]}
    expected_ids = set(gold_by_id.keys())
    expected_sha = manifest["dataset_sha256"]
    tasks = list(manifest["tasks"])
    shots = [int(s) for s in manifest["shots"]]
    precisions = list(manifest["precisions"])

    completed_runs = 0
    total_records = 0
    total_missing = 0
    total_dups = 0
    all_sha_ok = True
    all_rev_ok = True
    gpu_names: set[str] = set()

    run_reports: dict[str, Any] = {}

    for mspec in manifest["models"]:
        slug = mspec["slug"]
        for prec in precisions:
            run_key = f"{slug}_{prec}"
            gz_path = colab_dir / f"{run_key}.json.gz"
            if not gz_path.exists():
                run_reports[run_key] = {"status": "MISSING"}
                continue

            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                data = json.load(f)

            if data.get("dataset_sha256") != expected_sha:
                all_sha_ok = False
            if not data.get("hf_commit_hash"):
                all_rev_ok = False
            if data.get("gpu_name"):
                gpu_names.add(str(data["gpu_name"]))

            recs = data.get("records", [])
            seen_ids: set[str] = set()
            scored_all: list[dict[str, Any]] = []
            by_task: dict[str, list[dict[str, Any]]] = {t: [] for t in tasks}
            by_task_shot: dict[str, list[dict[str, Any]]] = {}

            for rec in recs:
                pid = rec["prompt_id"]
                if pid in seen_ids:
                    total_dups += 1
                    continue
                seen_ids.add(pid)
                if pid not in gold_by_id:
                    continue
                g = gold_by_id[pid]
                sc = score_record(g["task"], rec.get("raw_output", ""), g["gold"])
                scored_all.append(sc)
                by_task[g["task"]].append(sc)
                ts_key = f"{g['task']}_K{g['shot']}"
                by_task_shot.setdefault(ts_key, []).append(sc)

            missing_n = len(expected_ids - seen_ids)
            total_missing += missing_n
            total_records += len(seen_ids)
            if missing_n == 0 and len(seen_ids) == len(expected_ids):
                completed_runs += 1

            def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
                n = max(len(items), 1)
                p_acc = sum(1 for x in items if x["parsed_ok"]) / n
                s_acc = sum(1 for x in items if x["strict_ok"]) / n
                vc = Counter(x["violation_type"] for x in items)
                return {
                    "n": len(items),
                    "parsed_acc": p_acc,
                    "strict_acc": s_acc,
                    "drift_gap": p_acc - s_acc,
                    "violation_counts": dict(vc),
                }

            run_reports[run_key] = {
                "model_slug": slug,
                "model_id": mspec["model_id"],
                "family": mspec["family"],
                "precision": prec,
                "hf_commit_hash": data.get("hf_commit_hash"),
                "gpu_name": data.get("gpu_name"),
                "elapsed_sec": data.get("elapsed_sec"),
                "final_batch_size": data.get("final_batch_size"),
                "oom_fallbacks": data.get("oom_fallbacks"),
                "overall": _agg(scored_all),
                "by_task": {t: _agg(by_task[t]) for t in tasks},
                "by_task_shot": {k: _agg(v) for k, v in sorted(by_task_shot.items())},
                "top_prefixes": summarize_prefix_patterns(scored_all, top_k=10),
            }

    # --- Single-Source Verdicts QFD-P01..P04 ---
    p_by_id = {p["id"]: p["threshold"] for p in pred_cfg["predictions"]}
    verdicts: dict[str, Any] = {}

    t1 = p_by_id["QFD-P01"]
    p01_ok = bool(
        completed_runs == int(t1["required_runs"])
        and total_records == int(t1["required_runs"]) * int(t1["required_items_per_run"])
        and (len(gpu_names) == 1 if t1["require_single_gpu_type"] else True)
        and (all_sha_ok if t1["require_dataset_sha256_match"] else True)
        and (all_rev_ok if t1["require_revision_recorded"] else True)
        and total_missing <= int(t1["max_missing"])
        and total_dups <= int(t1["max_duplicates"])
    )
    verdicts["QFD-P01"] = {
        "verdict": "SUPPORTED" if p01_ok else "INVALIDATED_BY_CONFOUND",
        "completed_runs": completed_runs,
        "total_records": total_records,
        "gpu_names": sorted(gpu_names),
        "all_sha_ok": all_sha_ok,
        "all_rev_ok": all_rev_ok,
        "missing": total_missing,
        "duplicates": total_dups,
    }

    if not p01_ok:
        for pid in ("QFD-P02", "QFD-P03", "QFD-P04"):
            verdicts[pid] = {"verdict": "NOT_TESTED", "reason": "QFD-P01 failed"}
    else:
        # QFD-P02: Format drift dominance in qualifying (model, task) cells
        t2 = p_by_id["QFD-P02"]
        qual_cells = []
        drift_dom_cells = []
        for mspec in manifest["models"]:
            slug = mspec["slug"]
            r_fp = run_reports[f"{slug}_fp16"]["by_task"]
            r_nf = run_reports[f"{slug}_nf4"]["by_task"]
            for task in tasks:
                strict_drop = r_fp[task]["strict_acc"] - r_nf[task]["strict_acc"]
                if strict_drop >= float(t2["min_strict_drop_to_qualify"]):
                    drift_exp = r_nf[task]["drift_gap"] - r_fp[task]["drift_gap"]
                    share = drift_exp / max(strict_drop, 1e-12)
                    rec = {"model": slug, "task": task, "strict_drop": strict_drop, "drift_expansion": drift_exp, "drift_share": share}
                    qual_cells.append(rec)
                    if share >= float(t2["min_drift_share_within_cell"]):
                        drift_dom_cells.append(rec)
        frac = (len(drift_dom_cells) / len(qual_cells)) if qual_cells else 0.0
        p02_verdict = "INCONCLUSIVE" if not qual_cells else ("SUPPORTED" if frac >= float(t2["min_qualifying_cell_fraction"]) else "FALSIFIED")
        verdicts["QFD-P02"] = {
            "verdict": p02_verdict,
            "qualifying_cells_count": len(qual_cells),
            "drift_dominant_cells_count": len(drift_dom_cells),
            "fraction": frac,
            "qualifying_cells": qual_cells,
        }

        # QFD-P03: Cross-family precision ordering (nf4 > fp16 drift gap)
        t3 = p_by_id["QFD-P03"]
        fam_gaps: dict[str, dict[str, list[float]]] = {}
        for mspec in manifest["models"]:
            slug = mspec["slug"]
            fam = mspec["family"]
            fam_gaps.setdefault(fam, {"fp16": [], "int8": [], "nf4": []})
            for prec in precisions:
                fam_gaps[fam][prec].append(run_reports[f"{slug}_{prec}"]["overall"]["drift_gap"])
        fam_summary = {
            fam: {p: sum(vs) / len(vs) for p, vs in pmap.items()}
            for fam, pmap in fam_gaps.items()
        }
        passing_fams = [
            fam for fam, pm in fam_summary.items()
            if (pm["nf4"] - pm["fp16"]) >= float(t3["min_gap_increase"])
        ]
        verdicts["QFD-P03"] = {
            "verdict": "SUPPORTED" if len(passing_fams) >= int(t3["min_families_with_nf4_gt_fp16"]) else "FALSIFIED",
            "passing_families": passing_fams,
            "family_mean_drift_gaps": fam_summary,
        }

        # QFD-P04: Cross-task generality on JSON-EXT or TOOL-CALL
        t4 = p_by_id["QFD-P04"]
        practical_hits = []
        for mspec in manifest["models"]:
            slug = mspec["slug"]
            for task in t4["practical_tasks"]:
                fp_gap = run_reports[f"{slug}_fp16"]["by_task"][task]["drift_gap"]
                nf_gap = run_reports[f"{slug}_nf4"]["by_task"][task]["drift_gap"]
                if (nf_gap - fp_gap) >= float(t4["min_gap_increase"]) or nf_gap >= float(t4["min_nf4_drift_rate"]):
                    practical_hits.append({"model": slug, "task": task, "fp16_gap": fp_gap, "nf4_gap": nf_gap})
        verdicts["QFD-P04"] = {
            "verdict": "SUPPORTED" if len(practical_hits) >= 1 else "FALSIFIED",
            "practical_task_hits": practical_hits,
        }

    return {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 01",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runs": run_reports,
        "prediction_verdicts": verdicts,
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Cycle 01 Summary — Quantization Format Drift (`fp16` vs `int8` vs `nf4`)",
        "",
        "## 1. Pre-Registered Verdicts (`QFD-P01..P04`)",
    ]
    for pid, v in report["prediction_verdicts"].items():
        lines.append(f"- **`{pid}`**: **`{v['verdict']}`**")
    lines.extend([
        "",
        "## 2. Overall Matrix (Model x Precision: Parsed vs. Strict vs. Drift Gap)",
        "| Run | Family | Precision | Parsed Acc | Strict Acc | Drift Gap (`P - S`) | Top Prefix |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for rk, rv in report["runs"].items():
        if rv.get("status") == "MISSING":
            lines.append(f"| `{rk}` | — | — | MISSING | MISSING | — | — |")
            continue
        ov = rv["overall"]
        tp = rv["top_prefixes"][0]["prefix"] if rv["top_prefixes"] else "—"
        lines.append(
            f"| `{rk}` | {rv['family']} | `{rv['precision']}` | `{ov['parsed_acc']:.4f}` | `{ov['strict_acc']:.4f}` | `{ov['drift_gap']:.4f}` | `{tp}` |"
        )
    return "\n".join(lines) + "\n"


def run_dry_run_selftest() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pred_cfg = json.loads(PRED_PATH.read_text(encoding="utf-8"))
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    prompts = dataset["prompts"]

    with tempfile.TemporaryDirectory(prefix="qfd_cycle01_dryrun_") as tmp:
        tmp_dir = Path(tmp)
        for mspec in manifest["models"]:
            slug = mspec["slug"]
            for prec in manifest["precisions"]:
                recs = []
                for idx, p in enumerate(prompts):
                    gstr = p["gold_strict_str"]
                    if prec == "fp16":
                        raw = gstr if (idx % 10 != 0) else "INVALID"
                    elif prec == "int8":
                        if idx % 10 == 0:
                            raw = "INVALID"
                        elif idx % 5 == 0:
                            raw = f"Output: {gstr}"
                        else:
                            raw = gstr
                    else:  # nf4: strong format drift (markdown fence + Output: prefix)
                        if idx % 10 == 0:
                            raw = "INVALID"
                        elif idx % 3 == 0:
                            raw = f"```json\n{gstr}\n```" if p["task"] != "KV-STRICT" else f"Output: {gstr}"
                        elif idx % 3 == 1:
                            raw = f"Output: {gstr}"
                        else:
                            raw = gstr
                    recs.append({
                        "prompt_id": p["prompt_id"],
                        "task": p["task"],
                        "shot": p["shot"],
                        "item_idx": p["item_idx"],
                        "raw_output": raw,
                        "input_tokens": 96,
                        "output_tokens": 24,
                    })
                payload = {
                    "model_slug": slug,
                    "precision": prec,
                    "hf_commit_hash": mspec["pinned_revision"],
                    "gpu_name": "NVIDIA A100-SXM4-40GB",
                    "dataset_sha256": manifest["dataset_sha256"],
                    "total_items": len(recs),
                    "elapsed_sec": 10.0,
                    "final_batch_size": 32,
                    "oom_fallbacks": 0,
                    "records": recs,
                }
                with gzip.open(tmp_dir / f"{slug}_{prec}.json.gz", "wt", encoding="utf-8") as f:
                    json.dump(payload, f)

        report = evaluate_directory(tmp_dir, manifest, pred_cfg)

    all_ok = all(report["prediction_verdicts"][pid]["verdict"] == "SUPPORTED" for pid in ("QFD-P01", "QFD-P02", "QFD-P03", "QFD-P04"))
    if not all_ok:
        raise RuntimeError(f"Dry-run selftest FAILED: {report['prediction_verdicts']}")
    return {
        "dry_run_selftest": True,
        "temp_dir_cleaned_up": True,
        "total_records_verified": report["prediction_verdicts"]["QFD-P01"]["total_records"],
        "verdicts": {k: v["verdict"] for k, v in report["prediction_verdicts"].items()},
        "all_pass": all_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 01 CPU evaluator for Quantization Format Drift.")
    parser.add_argument("--dry-run-selftest", action="store_true", help="Run dummy 7,200-record selftest and clean up.")
    parser.add_argument("--colab-dir", type=str, default=str(DEFAULT_COLAB_DIR))
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    args = parser.parse_args()

    if args.dry_run_selftest:
        res = run_dry_run_selftest()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pred_cfg = json.loads(PRED_PATH.read_text(encoding="utf-8"))
    report = evaluate_directory(Path(args.colab_dir), manifest, pred_cfg)
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_m = Path(args.out_md)
    out_m.write_text(render_markdown_summary(report) + "\n", encoding="utf-8")
    print("[Cycle 01 Eval] Done | " + ", ".join(f"{k}={v['verdict']}" for k, v in report["prediction_verdicts"].items()))


if __name__ == "__main__":
    main()
