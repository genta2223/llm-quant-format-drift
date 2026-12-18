"""Pre-Publication CPU Polish Suite (`experiments/polish_cycle03_for_paper.py`).

Executes 5 Append-Only pre-publication audits requested by `INDEPENDENT-QFD-CYCLE03`:
  1. `Raw_Log_Integrity_Verification`: All 35 `.json.gz` files across Cycles 01, 02, 03
     (prompt_id set equality, zero dup/missing/extra, pinned_revision, dataset_sha256, GPU).
  2. `Statistical_Test_Validation`:
     - QFD3-P03: Paired sign-flip permutation test under H0 (B=10,000, one-sided & two-sided)
       + Wilcoxon signed-rank normal approximation + Holm-Bonferroni across 3 models per quant.
     - QFD3-P04: Permutation test (B=10,000) for point-biserial r and Spearman rho + Holm-Bonferroni
       across all 7 qualifying cells + outlier/sign-reversal diagnostic on
       `qwen25_3b_fp4_proper_eos / JSON-EXT-CLEAN`.
  3. `Boundary_Probability_Saturation_Analysis`: fp16 proper_eos initial probability mean, median,
     P >= 0.99 and P >= 0.999 saturation rates by model, task, and probe kind (boundary vs control).
  4. `FP4_Semantic_Error_Decomposition`: 4-way exclusive decomposition + field-level failure breakdown
     + category-wise mean P(boundary) for the 3 negatively correlated FP4 cells.
  5. `Stop_Token_Frequency_Audit`: Exact `stop_token_id` distribution, `hit_max_new_tokens`,
     and mean/median `generated_token_count` across all 8 Exp A (`phi35_mini`) runs x 3 tasks.

Outputs:
  - `results/paper_cpu_polish.json`
  - `results/paper_cpu_polish_report.md`

Strict invariant: AST assert == 0, stdlib only (plus Append-Only `src.scoring_v2`).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import (
    KV_CODE_RE,
    KV_PRIORITY_RE,
    KV_REGION_RE,
    _extract_top_level_json_objects,
    score_record_v2,
)

OUT_JSON = REPO_ROOT / "results" / "paper_cpu_polish.json"
OUT_MD = REPO_ROOT / "results" / "paper_cpu_polish_report.md"

PERM_B = 10000
SEED = 20261220


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    return pearson_r(_rank_list(xs), _rank_list(ys))


def paired_sign_flip_permutation(
    diffs: list[float],
    n_perm: int = PERM_B,
    seed: int = SEED,
) -> dict[str, float]:
    n = len(diffs)
    obs_sum = sum(diffs)
    obs_mean = obs_sum / n if n else 0.0
    abs_obs = abs(obs_sum)
    nz = [d for d in diffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return {
            "obs_mean": 0.0,
            "n_nonzero": 0,
            "p_perm_one_sided_gt0": 1.0,
            "p_perm_two_sided": 1.0,
        }

    tot_nz = sum(nz)
    rng = random.Random(seed)
    ge_one = 0
    ge_two = 0
    eps = 1e-15
    for _ in range(n_perm):
        # Flip each nonzero element with prob 0.5: sum(s_i * d_i) = 2 * sum(pos_picked) - tot_nz
        pos_sum = 0.0
        for v in nz:
            if rng.random() < 0.5:
                pos_sum += v
        perm_sum = 2.0 * pos_sum - tot_nz
        if perm_sum >= obs_sum - eps:
            ge_one += 1
        if abs(perm_sum) >= abs_obs - eps:
            ge_two += 1

    return {
        "obs_mean": round(obs_mean, 6),
        "n_nonzero": m,
        "p_perm_one_sided_gt0": round((ge_one + 1.0) / (n_perm + 1.0), 6),
        "p_perm_two_sided": round((ge_two + 1.0) / (n_perm + 1.0), 6),
    }


def wilcoxon_signed_rank_normal(diffs: list[float]) -> dict[str, float]:
    nz = [d for d in diffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "z": 0.0, "p_one_sided_gt0": 1.0, "p_two_sided": 1.0}
    abs_vals = [abs(d) for d in nz]
    ranks = _rank_list(abs_vals)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    mean_w = m * (m + 1.0) / 4.0

    # Tie correction
    counts = Counter(abs_vals)
    tie_corr = sum(c * c * c - c for c in counts.values() if c > 1) / 48.0
    var_w = (m * (m + 1.0) * (2.0 * m + 1.0)) / 24.0 - tie_corr
    if var_w <= 1e-15:
        return {"n_nonzero": m, "w_plus": round(w_plus, 3), "z": 0.0, "p_one_sided_gt0": 1.0, "p_two_sided": 1.0}

    z = (w_plus - mean_w) / math.sqrt(var_w)
    p_two = math.erfc(abs(z) / math.sqrt(2.0))
    p_one = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 3),
        "z": round(z, 4),
        "p_one_sided_gt0": round(p_one, 8),
        "p_two_sided": round(p_two, 8),
    }


def binary_corr_permutation(
    xs: list[float],
    ys: list[int],
    n_perm: int = PERM_B,
    seed: int = SEED,
) -> dict[str, float]:
    """Exact permutation test (shuffling binary y) for both point-biserial r and Spearman rho."""
    n = len(xs)
    k = sum(ys)
    obs_r = pearson_r(xs, [float(y) for y in ys])
    rx = _rank_list(xs)
    obs_rho = pearson_r(rx, [float(y) for y in ys])

    # Because y is binary with fixed k ones, Pearson r(x, y) is strictly linear in sum(x_i for y_i==1)
    # and Spearman rho(x, y) is strictly linear in sum(rx_i for y_i==1).
    mx = sum(xs) / n
    mrx = sum(rx) / n
    obs_sx = abs(sum(x for x, y in zip(xs, ys) if y == 1) - k * mx)
    obs_sr = abs(sum(r for r, y in zip(rx, ys) if y == 1) - k * mrx)

    rng = random.Random(seed)
    idx_list = list(range(n))
    ge_r = 0
    ge_rho = 0
    eps = 1e-12
    for _ in range(n_perm):
        picked = rng.sample(idx_list, k)
        sx = abs(sum(xs[i] for i in picked) - k * mx)
        sr = abs(sum(rx[i] for i in picked) - k * mrx)
        if sx >= obs_sx - eps:
            ge_r += 1
        if sr >= obs_sr - eps:
            ge_rho += 1

    return {
        "point_biserial_r": round(obs_r, 6),
        "spearman_rho": round(obs_rho, 6),
        "p_perm_r_two_sided": round((ge_r + 1.0) / (n_perm + 1.0), 6),
        "p_perm_rho_two_sided": round((ge_rho + 1.0) / (n_perm + 1.0), 6),
    }


def audit_1_raw_log_integrity() -> dict[str, Any]:
    cycles = [
        ("Cycle 01", "experiments/cycle01_manifest.json", "results/cycle01_colab", "records"),
        ("Cycle 02", "experiments/cycle02_manifest.json", "results/cycle02_colab", "free_gen_records"),
        ("Cycle 03", "experiments/cycle03_manifest.json", "results/cycle03_colab", "free_gen_records"),
    ]
    rows: list[dict[str, Any]] = []
    all_pass = True

    for cycle_name, man_rel, colab_rel, rec_key in cycles:
        manifest = json.loads((REPO_ROOT / man_rel).read_text(encoding="utf-8"))
        ds_path = REPO_ROOT / manifest["dataset_path"]
        actual_ds_sha = sha256_file(ds_path)
        ds_sha_ok = actual_ds_sha == manifest["dataset_sha256"]
        with gzip.open(ds_path, "rt", encoding="utf-8") as f:
            ds = json.load(f)
        expected_ids = {p["prompt_id"] for p in ds["prompts"]}
        models_by_slug = {m["slug"]: m for m in manifest["models"]}

        # Determine run list
        if "runs" in manifest:
            run_specs = [
                (r["run_id"], r["model_slug"], r["precision"], r["run_tf_probes"])
                for r in manifest["runs"]
            ]
        else:
            run_specs = []
            for slug in manifest["execution_order"]:
                for prec in manifest["precisions"]:
                    run_specs.append((f"{slug}_{prec}", slug, prec, cycle_name == "Cycle 02"))

        colab_dir = REPO_ROOT / colab_rel
        for run_id, slug, prec, expect_tf in run_specs:
            p = colab_dir / f"{run_id}.json.gz"
            if not p.exists():
                all_pass = False
                rows.append({"cycle": cycle_name, "run_id": run_id, "status": "FAIL_MISSING"})
                continue
            data = json.load(gzip.open(p, "rt", encoding="utf-8"))
            recs = data.get(rec_key, [])
            rec_ids = [r["prompt_id"] for r in recs]
            rec_id_set = set(rec_ids)
            dup_count = len(rec_ids) - len(rec_id_set)
            missing_count = len(expected_ids - rec_id_set)
            extra_count = len(rec_id_set - expected_ids)
            rev_ok = data.get("pinned_revision") == models_by_slug[slug]["pinned_revision"]
            file_ds_sha_ok = data.get("dataset_sha256") == manifest["dataset_sha256"]
            n_tf = len(data.get("teacher_forcing_probes", []))
            tf_ok = (n_tf > 0) if expect_tf else (n_tf == 0)

            passed = (
                ds_sha_ok
                and file_ds_sha_ok
                and rev_ok
                and dup_count == 0
                and missing_count == 0
                and extra_count == 0
                and tf_ok
            )
            if not passed:
                all_pass = False

            rows.append(
                {
                    "cycle": cycle_name,
                    "run_id": run_id,
                    "model_slug": slug,
                    "precision": prec,
                    "gpu_name": data.get("gpu_name"),
                    "n_records": len(recs),
                    "n_tf_probes": n_tf,
                    "dup_ids": dup_count,
                    "missing_ids": missing_count,
                    "extra_ids": extra_count,
                    "revision_ok": rev_ok,
                    "dataset_sha_ok": file_ds_sha_ok and ds_sha_ok,
                    "status": "PASS" if passed else "FAIL",
                }
            )

    return {
        "total_files_checked": len(rows),
        "all_pass": all_pass,
        "pass_count": sum(1 for r in rows if r["status"] == "PASS"),
        "by_cycle_counts": dict(Counter(r["cycle"] for r in rows)),
        "rows": rows,
    }


def _load_cycle03() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = json.loads((REPO_ROOT / "experiments" / "cycle03_manifest.json").read_text(encoding="utf-8"))
    with gzip.open(REPO_ROOT / manifest["dataset_path"], "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    runs: dict[str, Any] = {}
    for rc in manifest["runs"]:
        rid = rc["run_id"]
        with gzip.open(REPO_ROOT / "results" / "cycle03_colab" / f"{rid}.json.gz", "rt", encoding="utf-8") as f:
            runs[rid] = json.load(f)
    return manifest, dataset, runs


def audit_2_statistical_validation(
    manifest: dict[str, Any],
    dataset: dict[str, Any],
    runs: dict[str, Any],
) -> dict[str, Any]:
    prompts = dataset["prompts"]
    prompt_by_id = {p["prompt_id"]: p for p in prompts}

    # Index TF probes by run -> prompt_id -> probe_name
    tf_index: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for rc in manifest["runs"]:
        if not rc["run_tf_probes"]:
            continue
        rid = rc["run_id"]
        by_pid: dict[str, dict[str, dict[str, Any]]] = {}
        for pr in runs[rid]["teacher_forcing_probes"]:
            by_pid.setdefault(pr["prompt_id"], {})[pr["probe_name"]] = pr
        tf_index[rid] = by_pid

    # --- P03: Sign-flip permutation + Wilcoxon + Holm ---
    p03_out: dict[str, dict[str, Any]] = {"nf4": {}, "fp4": {}}
    for q in ("nf4", "fp4"):
        p_one_map: dict[str, float] = {}
        p_two_map: dict[str, float] = {}
        w_two_map: dict[str, float] = {}
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            fp_tf = tf_index[f"{m}_fp16_proper_eos"]
            q_tf = tf_index[f"{m}_{q}_proper_eos"]
            diffs: list[float] = []
            for p in prompts:
                pid = p["prompt_id"]
                b_vals = []
                c_vals = []
                for pname, fp_pr in fp_tf[pid].items():
                    abs_d = abs(float(q_tf[pid][pname]["p_target"]) - float(fp_pr["p_target"]))
                    if fp_pr["kind"] == "boundary":
                        b_vals.append(abs_d)
                    else:
                        c_vals.append(abs_d)
                diffs.append((sum(b_vals) / len(b_vals)) - (sum(c_vals) / len(c_vals)))
            perm = paired_sign_flip_permutation(diffs, n_perm=PERM_B, seed=SEED)
            wilc = wilcoxon_signed_rank_normal(diffs)
            p_one_map[m] = perm["p_perm_one_sided_gt0"]
            p_two_map[m] = perm["p_perm_two_sided"]
            w_two_map[m] = wilc["p_two_sided"]
            p03_out[q][m] = {"permutation": perm, "wilcoxon": wilc}

        h_one = holm_bonferroni(p_one_map)
        h_two = holm_bonferroni(p_two_map)
        h_wilc = holm_bonferroni(w_two_map)
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            p03_out[q][m]["holm_p_perm_one_sided"] = h_one[m]
            p03_out[q][m]["holm_p_perm_two_sided"] = h_two[m]
            p03_out[q][m]["holm_p_wilcoxon_two_sided"] = h_wilc[m]

    # --- P04: 7 qualifying cells permutation + Holm + Qwen3B FP4 JSON-EXT outlier diagnostic ---
    p04_cells: list[dict[str, Any]] = []
    r_p_map: dict[str, float] = {}
    rho_p_map: dict[str, float] = {}
    qwen3b_fp4_json_diag: dict[str, Any] = {}

    for rc in manifest["runs"]:
        if not rc["run_tf_probes"]:
            continue
        rid = rc["run_id"]
        fg_by_pid = {r["prompt_id"]: r for r in runs[rid]["free_gen_records"]}
        for t in manifest["tasks"]:
            axis = "syntax_ok" if t == "KV-STRICT-CLEAN" else "strict_ok"
            pids = [p["prompt_id"] for p in prompts if p["task"] == t]
            xs: list[float] = []
            ys: list[int] = []
            for pid in pids:
                p = prompt_by_id[pid]
                sc = score_record_v2(t.replace("-CLEAN", ""), fg_by_pid[pid]["raw_output"], p["gold"])
                b_probs = [
                    float(pr["p_target"])
                    for pr in tf_index[rid][pid].values()
                    if pr["kind"] == "boundary"
                ]
                xs.append(sum(b_probs) / len(b_probs))
                ys.append(1 if sc[axis] else 0)
            n_pass = sum(ys)
            n_fail = len(ys) - n_pass
            if n_pass >= 10 and n_fail >= 10:
                key = f"{rid}:{t}"
                perm_res = binary_corr_permutation(xs, ys, n_perm=PERM_B, seed=SEED)
                r_p_map[key] = perm_res["p_perm_r_two_sided"]
                rho_p_map[key] = perm_res["p_perm_rho_two_sided"]
                p04_cells.append(
                    {
                        "cell_key": key,
                        "run_id": rid,
                        "task": t,
                        "axis": axis,
                        "n_pass": n_pass,
                        "n_fail": n_fail,
                        **perm_res,
                    }
                )
                if rid == "qwen25_3b_fp4_proper_eos" and t == "JSON-EXT-CLEAN":
                    s_xs = sorted(xs)
                    q_vals = statistics.quantiles(s_xs, n=4)
                    lt09 = [(x, y) for x, y in zip(xs, ys) if x < 0.9]
                    ge09 = [(x, y) for x, y in zip(xs, ys) if x >= 0.9]
                    ge099 = [(x, y) for x, y in zip(xs, ys) if x >= 0.99]
                    ge09_xs = [x for x, _ in ge09]
                    ge09_ys = [float(y) for _, y in ge09]
                    qwen3b_fp4_json_diag = {
                        "n": len(xs),
                        "min": round(s_xs[0], 6),
                        "q1": round(q_vals[0], 6),
                        "median": round(q_vals[1], 6),
                        "q3": round(q_vals[2], 6),
                        "max": round(s_xs[-1], 6),
                        "count_lt_0_9": len(lt09),
                        "lt_0_9_pass": sum(y for _, y in lt09),
                        "lt_0_9_fail": sum(1 - y for _, y in lt09),
                        "count_ge_0_9": len(ge09),
                        "ge_0_9_pass": sum(y for _, y in ge09),
                        "ge_0_9_fail": sum(1 - y for _, y in ge09),
                        "count_ge_0_99": len(ge099),
                        "ge_0_99_pass": sum(y for _, y in ge099),
                        "ge_0_99_fail": sum(1 - y for _, y in ge099),
                        "excluding_lt_0_9_pearson_r": round(pearson_r(ge09_xs, ge09_ys), 6),
                        "excluding_lt_0_9_spearman_rho": round(spearman_rho(ge09_xs, ge09_ys), 6),
                        "mean_p_pass": round(sum(x for x, y in zip(xs, ys) if y == 1) / n_pass, 6),
                        "mean_p_fail": round(sum(x for x, y in zip(xs, ys) if y == 0) / n_fail, 6),
                    }

    h_r = holm_bonferroni(r_p_map)
    h_rho = holm_bonferroni(rho_p_map)
    for cell in p04_cells:
        k = cell["cell_key"]
        cell["holm_p_r"] = h_r[k]
        cell["holm_p_rho"] = h_rho[k]

    return {
        "p03_null_tests": p03_out,
        "p04_holm_cells": p04_cells,
        "qwen25_3b_fp4_json_ext_outlier_diagnostic": qwen3b_fp4_json_diag,
    }


def audit_3_saturation_analysis(
    manifest: dict[str, Any],
    runs: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
        probes = runs[f"{m}_fp16_proper_eos"]["teacher_forcing_probes"]
        out[m] = {}
        for task_key in list(manifest["tasks"]) + ["ALL"]:
            out[m][task_key] = {}
            for kind in ("boundary", "control"):
                vals = [
                    float(pr["p_target"])
                    for pr in probes
                    if pr["kind"] == kind and (task_key == "ALL" or pr["task"] == task_key)
                ]
                n = len(vals)
                out[m][task_key][kind] = {
                    "n_probes": n,
                    "mean": round(sum(vals) / n, 6) if n else 0.0,
                    "median": round(statistics.median(vals), 6) if n else 0.0,
                    "min": round(min(vals), 6) if n else 0.0,
                    "sat_ge_0_99": round(sum(1 for v in vals if v >= 0.99) / n, 4) if n else 0.0,
                    "sat_ge_0_999": round(sum(1 for v in vals if v >= 0.999) / n, 4) if n else 0.0,
                }
    return out


def audit_4_fp4_error_decomposition(
    dataset: dict[str, Any],
    runs: dict[str, Any],
) -> dict[str, Any]:
    prompt_by_id = {p["prompt_id"]: p for p in dataset["prompts"]}
    targets = [
        ("phi35_mini_fp4_proper_eos", "JSON-EXT-CLEAN"),
        ("phi35_mini_fp4_proper_eos", "KV-STRICT-CLEAN"),
        ("qwen25_3b_fp4_proper_eos", "KV-STRICT-CLEAN"),
    ]
    out: dict[str, Any] = {}

    for rid, task in targets:
        fg_by_pid = {r["prompt_id"]: r for r in runs[rid]["free_gen_records"] if r["task"] == task}
        tf_by_pid: dict[str, list[float]] = {}
        for pr in runs[rid]["teacher_forcing_probes"]:
            if pr["task"] == task and pr["kind"] == "boundary":
                tf_by_pid.setdefault(pr["prompt_id"], []).append(float(pr["p_target"]))

        cats: dict[str, list[float]] = {
            "strict_pass": [],
            "wrapper_or_verbosity_drift": [],
            "delimiter_drop_drift": [],
            "semantic_or_syntax_failure": [],
        }
        sem_breakdown: Counter[str] = Counter()
        field_mismatches: Counter[str] = Counter()
        sample_fails: list[dict[str, Any]] = []

        for pid, rec in sorted(fg_by_pid.items()):
            p = prompt_by_id[pid]
            gold = p["gold"]
            raw = rec["raw_output"]
            sc = score_record_v2(task.replace("-CLEAN", ""), raw, gold)
            pb = sum(tf_by_pid[pid]) / len(tf_by_pid[pid])

            if sc["strict_ok"]:
                cats["strict_pass"].append(pb)
            elif sc["syntax_ok"]:
                cats["wrapper_or_verbosity_drift"].append(pb)
            elif sc["value_ok"]:
                cats["delimiter_drop_drift"].append(pb)
            else:
                cats["semantic_or_syntax_failure"].append(pb)
                if task == "JSON-EXT-CLEAN":
                    objs, saw_dup = _extract_top_level_json_objects(raw)
                    if saw_dup or not objs:
                        sem_breakdown["json_parse_or_dup_failure"] += 1
                    else:
                        obj = objs[0]
                        if set(obj.keys()) != set(gold.keys()):
                            sem_breakdown["missing_or_extra_keys"] += 1
                        else:
                            sem_breakdown["valid_schema_value_mismatch"] += 1
                            for fk in ("id", "date", "amount", "status"):
                                if obj.get(fk) != gold[fk] or (
                                    fk == "amount"
                                    and (not isinstance(obj.get(fk), int) or isinstance(obj.get(fk), bool))
                                ):
                                    field_mismatches[f"{fk}_mismatch"] += 1
                else:
                    # KV-STRICT-CLEAN
                    rm = KV_REGION_RE.findall(raw)
                    pm = KV_PRIORITY_RE.findall(raw)
                    cm = KV_CODE_RE.findall(raw)
                    if not (rm and pm and cm):
                        sem_breakdown["kv_missing_field_or_unparseable"] += 1
                    elif len(set(rm)) > 1 or len(set(pm)) > 1 or len(set(cm)) > 1:
                        sem_breakdown["kv_conflicting_multiple_values"] += 1
                    else:
                        sem_breakdown["kv_value_mismatch"] += 1
                        if rm[0] != gold["REGION"]:
                            field_mismatches["REGION_mismatch"] += 1
                        if pm[0] != gold["PRIORITY"]:
                            field_mismatches["PRIORITY_mismatch"] += 1
                        if cm[0] != gold["CODE"]:
                            field_mismatches["CODE_mismatch"] += 1

                if len(sample_fails) < 4:
                    sample_fails.append(
                        {
                            "prompt_id": pid,
                            "p_boundary": round(pb, 6),
                            "gold": gold,
                            "raw_output": raw[:180],
                        }
                    )

        cat_summary = {}
        for ck, vals in cats.items():
            cat_summary[ck] = {
                "count": len(vals),
                "mean_p_boundary": round(sum(vals) / len(vals), 6) if vals else None,
            }

        out[f"{rid}:{task}"] = {
            "n_items": len(fg_by_pid),
            "categories": cat_summary,
            "semantic_failure_subtypes": dict(sem_breakdown),
            "field_mismatch_counts": dict(field_mismatches),
            "sample_failures": sample_fails,
        }
    return out


def audit_5_stop_token_frequency(
    manifest: dict[str, Any],
    runs: dict[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for prec in ("fp16", "int8", "nf4", "fp4"):
        for eos_mode in ("legacy_eos", "proper_eos"):
            rid = f"phi35_mini_{prec}_{eos_mode}"
            run_data = runs[rid]
            for task in manifest["tasks"]:
                recs = [r for r in run_data["free_gen_records"] if r["task"] == task]
                stop_counts: Counter[str] = Counter()
                tok_lens: list[int] = []
                hit_max = 0
                for r in recs:
                    sid = r.get("stop_token_id")
                    stop_counts["None_max_len" if sid is None else str(sid)] += 1
                    tok_lens.append(int(r.get("generated_token_count", 0)))
                    if r.get("hit_max_new_tokens", False):
                        hit_max += 1
                rows.append(
                    {
                        "run_id": rid,
                        "precision": prec,
                        "eos_mode": eos_mode,
                        "task": task,
                        "used_eos_token_ids": run_data.get("used_eos_token_ids"),
                        "n": len(recs),
                        "stop_token_counts": dict(sorted(stop_counts.items())),
                        "hit_max_new_tokens": hit_max,
                        "mean_gen_tokens": round(sum(tok_lens) / len(tok_lens), 2),
                        "median_gen_tokens": round(statistics.median(tok_lens), 2),
                    }
                )
    return {
        "methodological_note": (
            "Raw generated token ID sequences were not stored in the Cycle 03 logs. "
            "Accordingly, we do NOT claim direct observation of the next-token transition immediately "
            "following <|end|> (32007); we strictly report the observed stop_token_id frequency distribution "
            "and the +1.0 token mean generation length difference between legacy_eos and proper_eos."
        ),
        "rows": rows,
    }


def render_report(payload: dict[str, Any]) -> str:
    a1 = payload["audit_1_raw_log_integrity"]
    a2 = payload["audit_2_statistical_validation"]
    a3 = payload["audit_3_saturation_analysis"]
    a4 = payload["audit_4_fp4_error_decomposition"]
    a5 = payload["audit_5_stop_token_frequency"]

    lines: list[str] = [
        "# Pre-Publication CPU Polish Report (`llm-quant-format-drift`, Commit 9)",
        "",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Permutation Resamples (`B`)**: `{PERM_B}` (`seed={SEED}`)",
        "",
        "## 1. Raw Log Integrity Verification (All 35 `.json.gz` Runs Across Cycles 01–03)",
        "",
        f"- **Total Files Checked**: **{a1['total_files_checked']}** (`{a1['by_cycle_counts']}`)",
        f"- **Result**: **{a1['pass_count']}/{a1['total_files_checked']} PASS** (`all_pass={a1['all_pass']}`, 0 duplicates, 0 missing IDs, 0 extra IDs, 100% `pinned_revision` & `dataset_sha256` match).",
        "",
        "## 2. Statistical Test Validation (`QFD3-P03` Null-Hypothesis Tests & `QFD3-P04` Holm Correction)",
        "",
        "### 2.1 `QFD3-P03`: Paired Sign-Flip Permutation (`B=10,000`) & Wilcoxon Signed-Rank",
        "",
        "| Quant | Model | Diff (B−C) | Perm `p` (1-sided) | Holm Perm `p` (1-sided) | Perm `p` (2-sided) | Wilcoxon `z` | Holm Wilcoxon `p` (2-sided) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for q in ("nf4", "fp4"):
        for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
            r = a2["p03_null_tests"][q][m]
            pm = r["permutation"]
            wl = r["wilcoxon"]
            lines.append(
                f"| `{q}` | `{m}` | {pm['obs_mean']:+.4f} | {pm['p_perm_one_sided_gt0']:.4f} "
                f"| **{r['holm_p_perm_one_sided']:.4f}** | {pm['p_perm_two_sided']:.4f} "
                f"| {wl['z']:+.2f} | {r['holm_p_wilcoxon_two_sided']:.6f} |"
            )

    lines.extend(
        [
            "",
            "### 2.2 `QFD3-P04`: Permutation Tests & 7-Cell Holm-Bonferroni Correction",
            "",
            "| Cell | Pass/Fail | Pearson `r` | Perm `p(r)` | Holm `p(r)` | Spearman `ρ` | Perm `p(ρ)` | Holm `p(ρ)` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in a2["p04_holm_cells"]:
        lines.append(
            f"| `{c['cell_key']}` | {c['n_pass']}/{c['n_fail']} | {c['point_biserial_r']:+.4f} "
            f"| {c['p_perm_r_two_sided']:.4f} | **{c['holm_p_r']:.4f}** | {c['spearman_rho']:+.4f} "
            f"| {c['p_perm_rho_two_sided']:.4f} | **{c['holm_p_rho']:.4f}** |"
        )

    qd = a2["qwen25_3b_fp4_json_ext_outlier_diagnostic"]
    lines.extend(
        [
            "",
            "### 2.3 Outlier Diagnostic: `qwen25_3b_fp4_proper_eos / JSON-EXT-CLEAN` (Pearson `+0.390` vs Spearman `-0.159`)",
            "",
            f"- Distribution of `P(boundary_eos)` (`n={qd['n']}`): `min={qd['min']}`, `Q1={qd['q1']}`, `median={qd['median']}`, `Q3={qd['q3']}`, `max={qd['max']}`.",
            f"- Extreme low-probability tail (`P < 0.90`): **{qd['count_lt_0_9']}** items (`pass={qd['lt_0_9_pass']}, fail={qd['lt_0_9_fail']}`).",
            f"- Saturated bulk (`P >= 0.90`): **{qd['count_ge_0_9']}** items (`pass={qd['ge_0_9_pass']}, fail={qd['ge_0_9_fail']}`); `P >= 0.99`: **{qd['count_ge_0_99']}** items (`pass={qd['ge_0_99_pass']}, fail={qd['ge_0_99_fail']}`).",
            f"- Excluding `P < 0.90` outliers: Pearson `r = {qd['excluding_lt_0_9_pearson_r']:+.4f}`, Spearman `ρ = {qd['excluding_lt_0_9_spearman_rho']:+.4f}`.",
            "",
            "## 3. Boundary Probability Saturation Analysis (`fp16`, `proper_eos`)",
            "",
            "| Model | Scope | Kind | Mean `P` | Median `P` | `P >= 0.99` | `P >= 0.999` |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for m in ("phi35_mini", "qwen25_3b", "qwen25_7b"):
        for scope in ("ALL", "JSON-EXT-CLEAN", "KV-STRICT-CLEAN", "TOOL-CALL-CLEAN"):
            for kind in ("boundary", "control"):
                s = a3[m][scope][kind]
                lines.append(
                    f"| `{m}` | `{scope}` | `{kind}` | {s['mean']:.4f} | {s['median']:.4f} "
                    f"| {s['sat_ge_0_99']*100:.1f}% | {s['sat_ge_0_999']*100:.1f}% |"
                )

    lines.extend(
        [
            "",
            "## 4. FP4 Semantic Error Decomposition (3 Negatively Correlated Cells)",
            "",
            "| Cell | `strict_pass` (mean `P_b`) | `wrapper_drift` | `delim_drop` | `semantic_fail` (mean `P_b`) | Subtypes & Field Mismatches |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for cell_key, info in a4.items():
        cs = info["categories"]
        sp = cs["strict_pass"]
        wd = cs["wrapper_or_verbosity_drift"]
        dd = cs["delimiter_drop_drift"]
        sf = cs["semantic_or_syntax_failure"]
        sp_p = f"{sp['mean_p_boundary']:.4f}" if sp["mean_p_boundary"] is not None else "-"
        sf_p = f"{sf['mean_p_boundary']:.4f}" if sf["mean_p_boundary"] is not None else "-"
        sub_txt = f"{info['semantic_failure_subtypes']} / {info['field_mismatch_counts']}"
        lines.append(
            f"| `{cell_key}` | {sp['count']} ({sp_p}) | {wd['count']} | {dd['count']} | {sf['count']} ({sf_p}) | `{sub_txt}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Stop Token Frequency Audit (Exp A: `phi35_mini`, All 8 Runs × 3 Tasks)",
            "",
            f"> **Methodological Note**: {a5['methodological_note']}",
            "",
            "| Precision | `eos_mode` | Task | `stop_token_id` Counts | `hit_max` | Mean Tok | Median Tok |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    for r in a5["rows"]:
        lines.append(
            f"| `{r['precision']}` | `{r['eos_mode']}` | `{r['task']}` | `{r['stop_token_counts']}` "
            f"| {r['hit_max_new_tokens']} | {r['mean_gen_tokens']:.1f} | {r['median_gen_tokens']:.1f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    a1 = audit_1_raw_log_integrity()
    if not a1["all_pass"]:
        raise RuntimeError("Raw log integrity verification failed on one or more files.")

    manifest, dataset, runs = _load_cycle03()
    a2 = audit_2_statistical_validation(manifest, dataset, runs)
    a3 = audit_3_saturation_analysis(manifest, runs)
    a4 = audit_4_fp4_error_decomposition(dataset, runs)
    a5 = audit_5_stop_token_frequency(manifest, runs)

    payload = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "audit": "Pre-Publication CPU Polish (Commit 9)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "perm_b": PERM_B,
        "seed": SEED,
        "audit_1_raw_log_integrity": a1,
        "audit_2_statistical_validation": a2,
        "audit_3_saturation_analysis": a3,
        "audit_4_fp4_error_decomposition": a4,
        "audit_5_stop_token_frequency": a5,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_report(payload), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    print(f"  Audit 1: {a1['pass_count']}/{a1['total_files_checked']} PASS")


if __name__ == "__main__":
    main()
