"""Cycle 03 CPU Evaluator & Prediction Scorer (`experiments/evaluate_cycle03.py`).

Evaluates the 14 Cycle 03 runs in `results/cycle03_colab/`:
  - 3-Axis Scoring via Append-Only `src/scoring_v2.py` (`task.replace("-CLEAN", "")`)
  - QFD3-P01 (MUST-02): Clean `JSON-EXT-CLEAN` fp16 baseline validity (>= 0.85 across all 3 models)
  - QFD3-P02 (MUST-01): `phi35_mini` 2x4 Stop-Config x Quantization DiD paired bootstrap 95% CI
  - QFD3-P03 (MUST-03): Boundary vs non-boundary control `|Delta P|` item-clustered bootstrap + Holm-Bonferroni (`nf4` primary, `fp4` companion)
  - QFD3-P04 (MUST-03): Boundary logit `P(target)` vs free-generation compliance point-biserial & Spearman correlation

Supports `--dry-run-selftest` to validate the entire pipeline on synthetic 14-run fixtures in a temporary directory.
Strict invariant: AST assert == 0.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import score_record_v2

MANIFEST_PATH = REPO_ROOT / "experiments" / "cycle03_manifest.json"
PREDICTIONS_PATH = REPO_ROOT / "predictions" / "cycle03_predictions.json"
DEFAULT_COLAB_DIR = REPO_ROOT / "results" / "cycle03_colab"
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "cycle03_evaluation.json"
DEFAULT_OUT_MD = REPO_ROOT / "results" / "cycle03_summary.md"

BOOT_B = 2000
BOOT_SEED = 20261220


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def bootstrap_mean_ci(
    values: list[float],
    n_boot: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_one_sided_gt0": 1.0}
    obs_mean = sum(values) / n
    rng = random.Random(seed)
    means: list[float] = []
    le_zero = 0
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += values[rng.randrange(n)]
        m = s / n
        means.append(m)
        if m <= 0.0:
            le_zero += 1
    means.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    p_one = (le_zero + 1.0) / (n_boot + 1.0)
    return {
        "mean": round(obs_mean, 6),
        "ci95_low": round(means[lo_idx], 6),
        "ci95_high": round(means[hi_idx], 6),
        "p_one_sided_gt0": round(p_one, 6),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p_val) in enumerate(items):
        adj = min(1.0, p_val * (m - rank))
        if adj < running_max:
            adj = running_max
        running_max = adj
        out[k] = round(adj, 6)
    return out


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    denom = math.sqrt(dx2 * dy2)
    if denom <= 1e-15:
        return 0.0
    return num / denom


def _rank_list(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    return pearson_r(_rank_list(xs), _rank_list(ys))


def bootstrap_corr_ci(
    xs: list[float],
    ys: list[float],
    n_boot: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    n = len(xs)
    obs_r = pearson_r(xs, ys)
    obs_rho = spearman_rho(xs, ys)
    rng = random.Random(seed)
    rs: list[float] = []
    for _ in range(n_boot):
        bx = []
        by = []
        for _j in range(n):
            idx = rng.randrange(n)
            bx.append(xs[idx])
            by.append(ys[idx])
        rs.append(pearson_r(bx, by))
    rs.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "point_biserial_r": round(obs_r, 6),
        "spearman_rho": round(obs_rho, 6),
        "ci95_low": round(rs[lo_idx], 6),
        "ci95_high": round(rs[hi_idx], 6),
    }


def evaluate_all(
    manifest: dict[str, Any],
    dataset: dict[str, Any],
    colab_dir: Path,
) -> dict[str, Any]:
    prompts = dataset["prompts"]
    prompt_by_id = {p["prompt_id"]: p for p in prompts}
    tasks = manifest["tasks"]

    run_summaries: dict[str, Any] = {}
    scored_by_run: dict[str, dict[str, dict[str, Any]]] = {}
    tf_by_run: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for run_cfg in manifest["runs"]:
        run_id = run_cfg["run_id"]
        path = colab_dir / f"{run_id}.json.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing Cycle 03 run output: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)

        fg_records = payload["free_gen_records"]
        if len(fg_records) != len(prompts):
            raise ValueError(f"{run_id}: expected {len(prompts)} free_gen_records, got {len(fg_records)}")

        per_item: dict[str, dict[str, Any]] = {}
        task_stats: dict[str, dict[str, Any]] = {}
        for t in tasks:
            task_stats[t] = {
                "n": 0,
                "value_ok": 0,
                "syntax_ok": 0,
                "strict_ok": 0,
                "hit_max_new_tokens": 0,
                "total_gen_tokens": 0,
                "drift_categories": {},
            }

        for rec in fg_records:
            pid = rec["prompt_id"]
            p = prompt_by_id[pid]
            t = p["task"]
            base_task = t.replace("-CLEAN", "")
            sc = score_record_v2(base_task, rec["raw_output"], p["gold"])
            per_item[pid] = sc

            st = task_stats[t]
            st["n"] += 1
            st["value_ok"] += int(sc["value_ok"])
            st["syntax_ok"] += int(sc["syntax_ok"])
            st["strict_ok"] += int(sc["strict_ok"])
            st["hit_max_new_tokens"] += int(bool(rec.get("hit_max_new_tokens", False)))
            st["total_gen_tokens"] += int(rec.get("generated_token_count", 0))
            dc = sc["drift_category"]
            st["drift_categories"][dc] = st["drift_categories"].get(dc, 0) + 1

        for t, st in task_stats.items():
            n = st["n"]
            st["value_ok_rate"] = round(st["value_ok"] / n, 4) if n else 0.0
            st["syntax_ok_rate"] = round(st["syntax_ok"] / n, 4) if n else 0.0
            st["strict_ok_rate"] = round(st["strict_ok"] / n, 4) if n else 0.0
            st["hit_max_rate"] = round(st["hit_max_new_tokens"] / n, 4) if n else 0.0
            st["mean_gen_tokens"] = round(st["total_gen_tokens"] / n, 2) if n else 0.0

        scored_by_run[run_id] = per_item

        # Index teacher-forcing probes by prompt_id
        tf_probes = payload.get("teacher_forcing_probes", [])
        if run_cfg["run_tf_probes"]:
            if len(tf_probes) != int(manifest["tf_probes_per_run"]):
                raise ValueError(
                    f"{run_id}: expected {manifest['tf_probes_per_run']} tf_probes, got {len(tf_probes)}"
                )
            by_pid: dict[str, list[dict[str, Any]]] = {}
            for pr in tf_probes:
                by_pid.setdefault(pr["prompt_id"], []).append(pr)
            tf_by_run[run_id] = by_pid

        run_summaries[run_id] = {
            "run_id": run_id,
            "experiment": run_cfg["experiment"],
            "model_slug": run_cfg["model_slug"],
            "precision": run_cfg["precision"],
            "eos_mode": run_cfg["eos_mode"],
            "used_eos_token_ids": payload.get("used_eos_token_ids"),
            "gpu_name": payload.get("gpu_name"),
            "free_gen_elapsed_sec": payload.get("free_gen_elapsed_sec"),
            "tf_elapsed_sec": payload.get("tf_elapsed_sec"),
            "by_task": task_stats,
        }

    # --- QFD3-P01: Clean JSON-EXT baseline validity ---
    p01_rates = {
        m: run_summaries[f"{m}_fp16_proper_eos"]["by_task"]["JSON-EXT-CLEAN"]["value_ok_rate"]
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b")
    }
    p01_min = min(p01_rates.values())
    p01_verdict = "SUPPORTED" if p01_min >= 0.85 else "FALSIFIED"

    # --- QFD3-P02: phi35_mini Stop-Config x Quantization DiD ---
    did_table: dict[str, dict[str, Any]] = {}
    p02_pass_tasks: list[str] = []
    for q in ("int8", "nf4", "fp4"):
        did_table[q] = {}
        for t in tasks:
            pids = [p["prompt_id"] for p in prompts if p["task"] == t]
            diffs: list[float] = []
            for pid in pids:
                y_ql = float(scored_by_run[f"phi35_mini_{q}_legacy_eos"][pid]["strict_ok"])
                y_fl = float(scored_by_run["phi35_mini_fp16_legacy_eos"][pid]["strict_ok"])
                y_qp = float(scored_by_run[f"phi35_mini_{q}_proper_eos"][pid]["strict_ok"])
                y_fp = float(scored_by_run["phi35_mini_fp16_proper_eos"][pid]["strict_ok"])
                diffs.append((y_ql - y_fl) - (y_qp - y_fp))
            boot = bootstrap_mean_ci(diffs, n_boot=BOOT_B, seed=BOOT_SEED)
            did_table[q][t] = {
                "n_items": len(pids),
                "strict_ok_fp16_legacy": run_summaries["phi35_mini_fp16_legacy_eos"]["by_task"][t]["strict_ok_rate"],
                "strict_ok_q_legacy": run_summaries[f"phi35_mini_{q}_legacy_eos"]["by_task"][t]["strict_ok_rate"],
                "strict_ok_fp16_proper": run_summaries["phi35_mini_fp16_proper_eos"]["by_task"][t]["strict_ok_rate"],
                "strict_ok_q_proper": run_summaries[f"phi35_mini_{q}_proper_eos"]["by_task"][t]["strict_ok_rate"],
                "did_mean": boot["mean"],
                "ci95_low": boot["ci95_low"],
                "ci95_high": boot["ci95_high"],
                "p_one_sided_gt0": boot["p_one_sided_gt0"],
            }
            if q == "nf4" and t in ("TOOL-CALL-CLEAN", "JSON-EXT-CLEAN"):
                if boot["mean"] >= 0.10 and boot["ci95_low"] > 0.0:
                    p02_pass_tasks.append(t)

    p02_verdict = "SUPPORTED" if len(p02_pass_tasks) >= 1 else "FALSIFIED"

    # --- QFD3-P03: Boundary vs Non-Boundary Control |Delta P| ---
    bvc_results: dict[str, dict[str, Any]] = {"nf4": {}, "fp4": {}}
    for q in ("nf4", "fp4"):
        raw_p_map: dict[str, float] = {}
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            fp16_tf = tf_by_run[f"{m}_fp16_proper_eos"]
            q_tf = tf_by_run[f"{m}_{q}_proper_eos"]
            item_diffs: list[float] = []
            b_shifts_all: list[float] = []
            c_shifts_all: list[float] = []
            for p in prompts:
                pid = p["prompt_id"]
                fp_map = {pr["probe_name"]: pr for pr in fp16_tf[pid]}
                q_map = {pr["probe_name"]: pr for pr in q_tf[pid]}
                b_vals: list[float] = []
                c_vals: list[float] = []
                for pname, fp_pr in fp_map.items():
                    abs_d = abs(float(q_map[pname]["p_target"]) - float(fp_pr["p_target"]))
                    if fp_pr["kind"] == "boundary":
                        b_vals.append(abs_d)
                    elif fp_pr["kind"] == "control":
                        c_vals.append(abs_d)
                b_mean = sum(b_vals) / len(b_vals)
                c_mean = sum(c_vals) / len(c_vals)
                b_shifts_all.append(b_mean)
                c_shifts_all.append(c_mean)
                item_diffs.append(b_mean - c_mean)
            boot = bootstrap_mean_ci(item_diffs, n_boot=BOOT_B, seed=BOOT_SEED)
            raw_p_map[m] = boot["p_one_sided_gt0"]
            bvc_results[q][m] = {
                "n_items": len(item_diffs),
                "mean_abs_shift_boundary": round(sum(b_shifts_all) / len(b_shifts_all), 6),
                "mean_abs_shift_control": round(sum(c_shifts_all) / len(c_shifts_all), 6),
                "diff_boundary_minus_control": boot["mean"],
                "ci95_low": boot["ci95_low"],
                "ci95_high": boot["ci95_high"],
                "p_one_sided_raw": boot["p_one_sided_gt0"],
            }
        adj_p = holm_bonferroni(raw_p_map)
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            bvc_results[q][m]["p_holm"] = adj_p[m]

    p03_passing_models = [
        m
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b")
        if (
            bvc_results["nf4"][m]["diff_boundary_minus_control"] > 0.0
            and bvc_results["nf4"][m]["ci95_low"] > 0.0
            and bvc_results["nf4"][m]["p_holm"] < 0.05
        )
    ]
    p03_verdict = "SUPPORTED" if len(p03_passing_models) >= 2 else "FALSIFIED"

    # --- QFD3-P04: Boundary Logit <-> Free-Generation Coupling ---
    coupling_cells: list[dict[str, Any]] = []
    qualifying_cells = 0
    p04_passing_cells: list[str] = []
    for run_cfg in manifest["runs"]:
        if not run_cfg["run_tf_probes"]:
            continue
        run_id = run_cfg["run_id"]
        for t in tasks:
            axis = "syntax_ok" if t == "KV-STRICT-CLEAN" else "strict_ok"
            pids = [p["prompt_id"] for p in prompts if p["task"] == t]
            xs: list[float] = []
            ys: list[float] = []
            for pid in pids:
                b_probs = [
                    float(pr["p_target"])
                    for pr in tf_by_run[run_id][pid]
                    if pr["kind"] == "boundary"
                ]
                xs.append(sum(b_probs) / len(b_probs))
                ys.append(float(scored_by_run[run_id][pid][axis]))
            n_pass = int(sum(ys))
            n_fail = len(ys) - n_pass
            qualifies = n_pass >= 10 and n_fail >= 10
            cell_rec: dict[str, Any] = {
                "run_id": run_id,
                "task": t,
                "axis": axis,
                "n_pass": n_pass,
                "n_fail": n_fail,
                "qualifies": qualifies,
            }
            if qualifies:
                qualifying_cells += 1
                corr = bootstrap_corr_ci(xs, ys, n_boot=BOOT_B, seed=BOOT_SEED)
                cell_rec.update(corr)
                if corr["point_biserial_r"] > 0.0 and corr["ci95_low"] > 0.0:
                    p04_passing_cells.append(f"{run_id}:{t}")
            coupling_cells.append(cell_rec)

    if qualifying_cells == 0:
        p04_verdict = "INCONCLUSIVE_NO_VARIANCE"
    elif len(p04_passing_cells) >= 1:
        p04_verdict = "SUPPORTED"
    else:
        p04_verdict = "FALSIFIED"

    verdicts = {
        "QFD3-P01": {
            "verdict": p01_verdict,
            "fp16_proper_json_ext_value_ok": p01_rates,
            "min_rate": p01_min,
            "threshold": 0.85,
        },
        "QFD3-P02": {
            "verdict": p02_verdict,
            "nf4_passing_tasks": p02_pass_tasks,
            "did_table": did_table,
        },
        "QFD3-P03": {
            "verdict": p03_verdict,
            "nf4_passing_models": p03_passing_models,
            "boundary_vs_control": bvc_results,
        },
        "QFD3-P04": {
            "verdict": p04_verdict,
            "qualifying_cell_count": qualifying_cells,
            "passing_cells": p04_passing_cells,
            "cells": coupling_cells,
        },
    }

    return {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 03",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": manifest["dataset_sha256"],
        "verdicts": verdicts,
        "run_summaries": run_summaries,
    }


def render_markdown(res: dict[str, Any]) -> str:
    v = res["verdicts"]
    lines = [
        "# Cycle 03 Evaluation Summary (`llm-quant-format-drift`)",
        "",
        f"- **Timestamp (UTC)**: `{res['timestamp_utc']}`",
        f"- **Dataset SHA-256**: `{res['dataset_sha256']}`",
        "",
        "## 1. Pre-Registered Prediction Verdicts (`QFD3-P01` .. `QFD3-P04`)",
        "",
        "| ID | Category | Verdict | Key Evidence |",
        "|---|---|---|---|",
        f"| `QFD3-P01` | Clean Baseline Validity | **{v['QFD3-P01']['verdict']}** | min fp16 `JSON-EXT-CLEAN` `value_ok` = `{v['QFD3-P01']['min_rate']}` (`{v['QFD3-P01']['fp16_proper_json_ext_value_ok']}`) |",
        f"| `QFD3-P02` | Stop-Config x Quant DiD | **{v['QFD3-P02']['verdict']}** | passing tasks (`nf4`) = `{v['QFD3-P02']['nf4_passing_tasks']}` |",
        f"| `QFD3-P03` | Boundary vs Control Logit Shift | **{v['QFD3-P03']['verdict']}** | passing models (`nf4`, Holm p<0.05) = `{v['QFD3-P03']['nf4_passing_models']}` |",
        f"| `QFD3-P04` | Boundary Logit <-> Free-Gen Coupling | **{v['QFD3-P04']['verdict']}** | qualifying={v['QFD3-P04']['qualifying_cell_count']}, passing={len(v['QFD3-P04']['passing_cells'])} |",
        "",
        "## 2. Experiment A (`phi35_mini` 2x4 Stop-Config x Precision DiD on `strict_ok`)",
        "",
        "| Precision | Task | `fp16` legacy | `q` legacy | `fp16` proper | `q` proper | DiD | 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for q in ("int8", "nf4", "fp4"):
        for t, row in v["QFD3-P02"]["did_table"][q].items():
            lines.append(
                f"| `{q}` | `{t}` | {row['strict_ok_fp16_legacy']:.3f} | {row['strict_ok_q_legacy']:.3f} "
                f"| {row['strict_ok_fp16_proper']:.3f} | {row['strict_ok_q_proper']:.3f} "
                f"| {row['did_mean']:+.4f} | [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] |"
            )

    lines.extend(
        [
            "",
            "## 3. Experiment B (Boundary vs Non-Boundary Control `|Delta P|`)",
            "",
            "| Quant | Model | Boundary `|ΔP|` | Control `|ΔP|` | Diff (B - C) | 95% CI | Holm p |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for q in ("nf4", "fp4"):
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            row = v["QFD3-P03"]["boundary_vs_control"][q][m]
            lines.append(
                f"| `{q}` | `{m}` | {row['mean_abs_shift_boundary']:.4f} | {row['mean_abs_shift_control']:.4f} "
                f"| {row['diff_boundary_minus_control']:+.4f} "
                f"| [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | {row['p_holm']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_dry_run_selftest(manifest: dict[str, Any], dataset: dict[str, Any]) -> None:
    prompts = dataset["prompts"]
    with tempfile.TemporaryDirectory(prefix="cycle03_selftest_") as tmp:
        tmp_dir = Path(tmp)
        rng = random.Random(20261220)
        for run_cfg in manifest["runs"]:
            run_id = run_cfg["run_id"]
            m = run_cfg["model_slug"]
            prec = run_cfg["precision"]
            eos_mode = run_cfg["eos_mode"]

            fg_records: list[dict[str, Any]] = []
            tf_probes: list[dict[str, Any]] = []

            for p in prompts:
                idx = int(p["item_idx"])
                t = p["task"]
                gstr = p["gold_strict_str"]

                # Craft deterministic synthetic behavior so all 4 predictions are tested end-to-end
                if m == "phi35_mini" and eos_mode == "legacy_eos" and t == "TOOL-CALL-CLEAN":
                    # Under legacy_eos: fp16 loops (strict fail 70%), nf4 stops cleanly (strict pass 80%) -> large positive DiD
                    if prec == "fp16":
                        raw_out = gstr if idx < 30 else (gstr + "\nExtra trailing loop")
                    else:
                        raw_out = gstr if idx < 80 else (gstr + "\nExtra trailing loop")
                elif m == "qwen25_3b" and prec == "nf4" and t == "KV-STRICT-CLEAN":
                    # Create variance (70 pass, 30 fail) coupled to boundary_comma probability
                    if idx < 70:
                        raw_out = gstr
                    else:
                        raw_out = gstr.replace(", ", " ")
                else:
                    # High clean baseline (>= 0.92)
                    raw_out = gstr if idx < 94 else (gstr + "\nNote: done")

                fg_records.append(
                    {
                        "prompt_id": p["prompt_id"],
                        "task": t,
                        "shot": 0,
                        "item_idx": idx,
                        "raw_output": raw_out,
                        "generated_token_count": 18,
                        "hit_max_new_tokens": False,
                        "stop_token_id": 32007 if eos_mode == "proper_eos" else 32000,
                        "stop_token_str": "<|end|>" if eos_mode == "proper_eos" else "<|endoftext|>",
                    }
                )

                if run_cfg["run_tf_probes"]:
                    for tf in p["tf_prefixes"]:
                        if prec == "fp16":
                            p_t = 0.95 if tf["kind"] == "boundary" else 0.96
                        else:
                            if tf["kind"] == "boundary":
                                # Larger shift at boundary; coupled to idx < 70 on qwen25_3b nf4 KV
                                if m == "qwen25_3b" and prec == "nf4" and t == "KV-STRICT-CLEAN":
                                    p_t = 0.88 if idx < 70 else 0.25
                                else:
                                    p_t = 0.72 + rng.uniform(-0.04, 0.04)
                            else:
                                # Tiny shift at non-boundary content control
                                p_t = 0.95 + rng.uniform(-0.01, 0.01)
                        tf_probes.append(
                            {
                                "prompt_id": p["prompt_id"],
                                "task": t,
                                "item_idx": idx,
                                "probe_name": tf["probe_name"],
                                "kind": tf["kind"],
                                "target_kind": tf["target_kind"],
                                "expected_next_str": tf["expected_next_str"],
                                "p_target": round(p_t, 6),
                                "p_first_tok": round(p_t, 6) if tf["target_kind"] == "next_str" else None,
                                "p_eos_total": round(p_t, 6) if tf["target_kind"] == "eos" else 0.01,
                                "p_newline": 0.02,
                                "p_comma_start": round(p_t, 6) if tf["target_kind"] == "comma" else 0.01,
                                "p_space_no_comma": 0.01,
                                "top5": [],
                            }
                        )

            payload = {
                "schema_version": "1.0",
                "run_id": run_id,
                "model_slug": m,
                "precision": prec,
                "eos_mode": eos_mode,
                "used_eos_token_ids": [32000] if eos_mode == "legacy_eos" else [32000, 32007],
                "gpu_name": "SYNTHETIC-SELFTEST",
                "free_gen_elapsed_sec": 1.0,
                "tf_elapsed_sec": 1.0 if run_cfg["run_tf_probes"] else 0.0,
                "free_gen_records": fg_records,
                "teacher_forcing_probes": tf_probes,
            }
            out_p = tmp_dir / f"{run_id}.json.gz"
            raw_b = json.dumps(payload).encode("utf-8")
            with gzip.GzipFile(filename=str(out_p), mode="wb", mtime=0) as gz:
                gz.write(raw_b)

        res = evaluate_all(manifest, dataset, tmp_dir)
        md = render_markdown(res)
        if not md.strip():
            raise RuntimeError("Markdown rendering produced empty output.")

        for pid in ("QFD3-P01", "QFD3-P02", "QFD3-P03", "QFD3-P04"):
            verdict = res["verdicts"][pid]["verdict"]
            if verdict != "SUPPORTED":
                raise RuntimeError(f"Dry-run selftest failed: {pid} expected SUPPORTED, got {verdict}")

        print("DRY-RUN SELFTEST PASS: all 14 synthetic runs evaluated cleanly.")
        for pid in ("QFD3-P01", "QFD3-P02", "QFD3-P03", "QFD3-P04"):
            print(f"  {pid}: {res['verdicts'][pid]['verdict']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Cycle 03 results")
    parser.add_argument("--colab-dir", type=str, default=str(DEFAULT_COLAB_DIR))
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    parser.add_argument("--dry-run-selftest", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_path = REPO_ROOT / manifest["dataset_path"]
    actual_sha = sha256_file(ds_path)
    if actual_sha != manifest["dataset_sha256"]:
        raise RuntimeError(f"Dataset SHA-256 mismatch: {actual_sha} != {manifest['dataset_sha256']}")

    with gzip.open(ds_path, "rt", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.dry_run_selftest:
        run_dry_run_selftest(manifest, dataset)
        return

    res = evaluate_all(manifest, dataset, Path(args.colab_dir))
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(res), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    for pid in ("QFD3-P01", "QFD3-P02", "QFD3-P03", "QFD3-P04"):
        print(f"  {pid}: {res['verdicts'][pid]['verdict']}")


if __name__ == "__main__":
    main()
