"""Cycle 01 Paired Diff Analysis, Exact McNemar Tests, and Verbosity Diagnostics
(`experiments/analyze_cycle01_paired_diffs.py`).

Pure Python standard library (uses `math.comb` for exact two-sided McNemar binomial p-values).
Read-only on existing Commit 1/2 artifacts. Outputs:
  - `results/cycle01_paired_diff_analysis.json`
  - `results/cycle01_paired_diff_report.md`

Strict invariant: CPU-only, AST assert == 0, append-only.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring import KV_RELAXED_RE, score_record

MANIFEST_PATH = REPO_ROOT / "experiments" / "cycle01_manifest.json"
DATASET_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"
COLAB_DIR = REPO_ROOT / "results" / "cycle01_colab"
OUT_JSON = REPO_ROOT / "results" / "cycle01_paired_diff_analysis.json"
OUT_MD = REPO_ROOT / "results" / "cycle01_paired_diff_report.md"


def mcnemar_exact_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided McNemar p-value via Binomial(n10 + n01, 0.5)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Compute sum_{i=0..k} C(n, i) * 0.5^n carefully using log or direct integer sum
    numer = sum(math.comb(n, i) for i in range(k + 1))
    p = 2.0 * numer / (2 ** n)
    return min(1.0, p)


def compute_paired_block(
    base_recs: list[dict[str, Any]],
    quant_recs: list[dict[str, Any]],
    key: str,
) -> dict[str, Any]:
    if len(base_recs) != len(quant_recs):
        raise ValueError(f"Mismatched paired lengths: {len(base_recs)} vs {len(quant_recs)}")
    n = len(base_recs)
    both_pass = 0
    both_fail = 0
    n10 = 0  # fp16 pass, quant fail (degradation)
    n01 = 0  # fp16 fail, quant pass (improvement)
    for b, q in zip(base_recs, quant_recs):
        bo = bool(b[key])
        qo = bool(q[key])
        if bo and qo:
            both_pass += 1
        elif (not bo) and (not qo):
            both_fail += 1
        elif bo and (not qo):
            n10 += 1
        else:
            n01 += 1
    p_val = mcnemar_exact_two_sided(n10, n01)
    return {
        "n": n,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "fp16_only_n10": n10,
        "quant_only_n01": n01,
        "net_delta": (n01 - n10) / max(n, 1),
        "mcnemar_exact_p": p_val,
    }


def classify_semantic_error_pattern(task: str, raw_output: str, gold: dict[str, Any]) -> str:
    raw = str(raw_output or "").strip()
    if not raw:
        return "empty_output"
    if task == "KV-STRICT":
        m = KV_RELAXED_RE.search(raw)
        if m is None:
            if "REGION" in raw or "PRIORITY" in raw or "CODE" in raw:
                return "partial_or_malformed_kv"
            return "unstructured_or_missing_kv"
        pred = {"REGION": m.group(1), "PRIORITY": m.group(2), "CODE": m.group(3)}
        wrong_fields = [k for k in ("REGION", "PRIORITY", "CODE") if pred[k] != gold[k]]
        return "wrong_value:" + "+".join(wrong_fields) if wrong_fields else "other_kv_error"
    if task == "JSON-EXT":
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return "no_valid_json_object"
        try:
            obj = json.loads(raw[start : end + 1])
        except Exception:
            return "json_syntax_error"
        if not isinstance(obj, dict):
            return "json_not_object"
        missing_keys = sorted(set(gold.keys()) - set(obj.keys()))
        extra_keys = sorted(set(obj.keys()) - set(gold.keys()))
        if missing_keys or extra_keys:
            return f"schema_mismatch(miss={','.join(missing_keys)};extra={','.join(extra_keys)})"
        wrong_vals = []
        for k, gv in gold.items():
            pv = obj.get(k)
            if isinstance(gv, int) and isinstance(pv, str) and pv.strip("$").isdigit():
                wrong_vals.append(f"{k}_as_str")
            elif pv != gv:
                wrong_vals.append(k)
        return "wrong_field:" + "+".join(wrong_vals) if wrong_vals else "other_json_error"
    return "other_error"


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    gold_by_id = {p["prompt_id"]: p for p in dataset["prompts"]}
    tasks = list(manifest["tasks"])
    shots = [int(s) for s in manifest["shots"]]
    precisions = list(manifest["precisions"])
    models = [m["slug"] for m in manifest["models"]]

    # Load and score all 12 runs keyed by prompt_id
    scored_runs: dict[str, dict[str, dict[str, Any]]] = {}
    for slug in models:
        for prec in precisions:
            rk = f"{slug}_{prec}"
            with gzip.open(COLAB_DIR / f"{rk}.json.gz", "rt", encoding="utf-8") as f:
                data = json.load(f)
            pmap: dict[str, dict[str, Any]] = {}
            for rec in data["records"]:
                pid = rec["prompt_id"]
                g = gold_by_id[pid]
                raw = str(rec.get("raw_output", ""))
                sc = score_record(g["task"], raw, g["gold"])
                pmap[pid] = {
                    "prompt_id": pid,
                    "task": g["task"],
                    "shot": int(g["shot"]),
                    "gold": g["gold"],
                    "gold_strict_str": g["gold_strict_str"],
                    "raw_output": raw,
                    "input_tokens": int(rec.get("input_tokens", 0)),
                    "output_tokens": int(rec.get("output_tokens", 0)),
                    "char_len": len(raw),
                    "line_count": len(raw.strip("\r\n").splitlines()) if raw.strip("\r\n") else 0,
                    **sc,
                }
            scored_runs[rk] = pmap

    ordered_pids = [p["prompt_id"] for p in dataset["prompts"]]

    # 1. Paired Transition Matrix & Exact McNemar Tests
    paired_by_model_task: dict[str, Any] = {}
    paired_by_model_task_shot: dict[str, Any] = {}
    for slug in models:
        paired_by_model_task[slug] = {}
        paired_by_model_task_shot[slug] = {}
        for comp_prec in ("int8", "nf4"):
            ckey = f"fp16_to_{comp_prec}"
            paired_by_model_task[slug][ckey] = {}
            paired_by_model_task_shot[slug][ckey] = {}
            base_map = scored_runs[f"{slug}_fp16"]
            quant_map = scored_runs[f"{slug}_{comp_prec}"]
            for task in tasks:
                pids_t = [pid for pid in ordered_pids if gold_by_id[pid]["task"] == task]
                b_list = [base_map[pid] for pid in pids_t]
                q_list = [quant_map[pid] for pid in pids_t]
                paired_by_model_task[slug][ckey][task] = {
                    "strict": compute_paired_block(b_list, q_list, "strict_ok"),
                    "parsed": compute_paired_block(b_list, q_list, "parsed_ok"),
                }
                for shot in shots:
                    ts_k = f"{task}_K{shot}"
                    pids_ts = [pid for pid in pids_t if int(gold_by_id[pid]["shot"]) == shot]
                    bts = [base_map[pid] for pid in pids_ts]
                    qts = [quant_map[pid] for pid in pids_ts]
                    paired_by_model_task_shot[slug][ckey][ts_k] = {
                        "strict": compute_paired_block(bts, qts, "strict_ok"),
                        "parsed": compute_paired_block(bts, qts, "parsed_ok"),
                    }

    # 2. Output Verbosity, Length & Truncation Check
    verbosity_stats: dict[str, Any] = {}
    for slug in models:
        verbosity_stats[slug] = {}
        for prec in precisions:
            verbosity_stats[slug][prec] = {}
            rmap = scored_runs[f"{slug}_{prec}"]
            for task in tasks:
                for shot in shots:
                    ts_k = f"{task}_K{shot}"
                    items = [rmap[pid] for pid in ordered_pids if gold_by_id[pid]["task"] == task and int(gold_by_id[pid]["shot"]) == shot]
                    clens = [x["char_len"] for x in items]
                    llens = [x["line_count"] for x in items]
                    otoks = [x["output_tokens"] for x in items]
                    trunc_cnt = sum(1 for x in items if x["char_len"] >= 280 or x["output_tokens"] >= 95)
                    verbosity_stats[slug][prec][ts_k] = {
                        "n": len(items),
                        "mean_chars": round(sum(clens) / len(clens), 2),
                        "median_chars": round(float(statistics.median(clens)), 2),
                        "max_chars": max(clens),
                        "mean_lines": round(sum(llens) / len(llens), 2),
                        "mean_output_tokens": round(sum(otoks) / len(otoks), 2),
                        "max_output_tokens": max(otoks),
                        "truncation_suspect_count": trunc_cnt,
                    }

    # Improved pairs (fp16_fail_nf4_pass on Strict) diagnostics for phi35_mini & smollm2_1p7b
    improvement_diagnostics: dict[str, Any] = {}
    for slug in ("phi35_mini", "smollm2_1p7b"):
        bmap = scored_runs[f"{slug}_fp16"]
        qmap = scored_runs[f"{slug}_nf4"]
        imp_pairs = [
            (bmap[pid], qmap[pid])
            for pid in ordered_pids
            if (not bmap[pid]["strict_ok"]) and qmap[pid]["strict_ok"]
        ]
        elim_vtypes = Counter(b["violation_type"] for b, _ in imp_pairs)
        b_chars = [b["char_len"] for b, _ in imp_pairs]
        q_chars = [q["char_len"] for _, q in imp_pairs]
        b_lines = [b["line_count"] for b, _ in imp_pairs]
        q_lines = [q["line_count"] for _, q in imp_pairs]
        trunc_in_imp = sum(1 for _, q in imp_pairs if q["output_tokens"] >= 95 or q["char_len"] >= 280)
        improvement_diagnostics[slug] = {
            "improved_pair_count": len(imp_pairs),
            "eliminated_fp16_violation_types": dict(elim_vtypes),
            "fp16_mean_chars": round(sum(b_chars) / max(len(b_chars), 1), 2),
            "nf4_mean_chars": round(sum(q_chars) / max(len(q_chars), 1), 2),
            "fp16_mean_lines": round(sum(b_lines) / max(len(b_lines), 1), 2),
            "nf4_mean_lines": round(sum(q_lines) / max(len(q_lines), 1), 2),
            "nf4_truncation_suspects_in_improved": trunc_in_imp,
        }

    # 3. Representative Examples (Cat A..E, up to 5 each) + Error Pattern Breakdown for Cat D & E
    def _pack_ex(b: dict[str, Any], q: dict[str, Any], err_pat: str | None = None) -> dict[str, Any]:
        out = {
            "prompt_id": b["prompt_id"],
            "task": b["task"],
            "shot": b["shot"],
            "gold_strict_str": b["gold_strict_str"],
            "fp16_vtype": b["violation_type"],
            "nf4_vtype": q["violation_type"],
            "fp16_raw": b["raw_output"][:240],
            "nf4_raw": q["raw_output"][:240],
        }
        if err_pat is not None:
            out["nf4_error_pattern"] = err_pat
        return out

    cat_a = [
        _pack_ex(scored_runs["phi35_mini_fp16"][pid], scored_runs["phi35_mini_nf4"][pid])
        for pid in ordered_pids
        if gold_by_id[pid]["task"] == "TOOL-CALL"
        and int(gold_by_id[pid]["shot"]) == 0
        and scored_runs["phi35_mini_fp16"][pid]["parsed_ok"]
        and (not scored_runs["phi35_mini_fp16"][pid]["strict_ok"])
        and scored_runs["phi35_mini_nf4"][pid]["strict_ok"]
    ][:5]

    cat_b = [
        _pack_ex(scored_runs["phi35_mini_fp16"][pid], scored_runs["phi35_mini_nf4"][pid])
        for pid in ordered_pids
        if gold_by_id[pid]["task"] == "JSON-EXT"
        and int(gold_by_id[pid]["shot"]) == 0
        and scored_runs["phi35_mini_fp16"][pid]["parsed_ok"]
        and (not scored_runs["phi35_mini_fp16"][pid]["strict_ok"])
        and scored_runs["phi35_mini_nf4"][pid]["strict_ok"]
    ][:5]

    cat_c = [
        _pack_ex(scored_runs["smollm2_1p7b_fp16"][pid], scored_runs["smollm2_1p7b_nf4"][pid])
        for pid in ordered_pids
        if gold_by_id[pid]["task"] == "KV-STRICT"
        and int(gold_by_id[pid]["shot"]) == 0
        and scored_runs["smollm2_1p7b_fp16"][pid]["violation_type"] == "extra_prefix"
        and scored_runs["smollm2_1p7b_nf4"][pid]["strict_ok"]
    ][:5]

    cat_d_all = []
    cat_d_patterns: Counter[str] = Counter()
    for pid in ordered_pids:
        if gold_by_id[pid]["task"] == "KV-STRICT":
            b = scored_runs["qwen25_3b_fp16"][pid]
            q = scored_runs["qwen25_3b_nf4"][pid]
            if b["strict_ok"] and (not q["strict_ok"]):
                pat = classify_semantic_error_pattern("KV-STRICT", q["raw_output"], b["gold"])
                cat_d_patterns[pat] += 1
                if len(cat_d_all) < 5:
                    cat_d_all.append(_pack_ex(b, q, pat))

    cat_e_all = []
    cat_e_patterns: Counter[str] = Counter()
    for pid in ordered_pids:
        if gold_by_id[pid]["task"] == "JSON-EXT":
            b = scored_runs["smollm2_1p7b_fp16"][pid]
            q = scored_runs["smollm2_1p7b_nf4"][pid]
            if b["strict_ok"] and (not q["strict_ok"]):
                pat = classify_semantic_error_pattern("JSON-EXT", q["raw_output"], b["gold"])
                cat_e_patterns[pat] += 1
                if len(cat_e_all) < 5:
                    cat_e_all.append(_pack_ex(b, q, pat))

    result = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 01 Paired Diff Analysis",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "paired_by_model_task": paired_by_model_task,
        "paired_by_model_task_shot": paired_by_model_task_shot,
        "verbosity_stats": verbosity_stats,
        "improvement_diagnostics_fp16_fail_nf4_pass": improvement_diagnostics,
        "degradation_error_patterns": {
            "Cat_D_qwen25_3b_KV_STRICT": dict(cat_d_patterns),
            "Cat_E_smollm2_1p7b_JSON_EXT": dict(cat_e_patterns),
        },
        "representative_examples": {
            "Cat_A_phi35_TOOL_CALL_K0_improved": cat_a,
            "Cat_B_phi35_JSON_EXT_K0_improved": cat_b,
            "Cat_C_smollm2_KV_STRICT_K0_improved": cat_c,
            "Cat_D_qwen25_3b_KV_STRICT_degraded": cat_d_all,
            "Cat_E_smollm2_JSON_EXT_degraded": cat_e_all,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render concise Markdown report
    md_lines = [
        "# Cycle 01 Paired Diff Analysis, Exact McNemar Tests & Verbosity Diagnostics",
        "",
        "## 1. Key Exact McNemar Test Results (`fp16 -> int8` and `fp16 -> nf4`, Aggregated by Model x Task)",
        "| Model | Transition | Task | Metric | `n10` (Deg.) | `n01` (Imp.) | Net Delta | Exact McNemar $p$ |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for slug in models:
        for ckey in ("fp16_to_int8", "fp16_to_nf4"):
            for task in tasks:
                for met in ("strict", "parsed"):
                    blk = paired_by_model_task[slug][ckey][task][met]
                    if blk["fp16_only_n10"] + blk["quant_only_n01"] > 0 and blk["mcnemar_exact_p"] < 0.05:
                        md_lines.append(
                            f"| `{slug}` | `{ckey}` | `{task}` | `{met}` | {blk['fp16_only_n10']} | {blk['quant_only_n01']} | `{blk['net_delta']:+.4f}` | `{blk['mcnemar_exact_p']:.3e}` |"
                        )

    md_lines.extend([
        "",
        "## 2. Improved Pairs Diagnostics (`fp16` Strict Fail -> `nf4` Strict Pass)",
    ])
    for slug, info in improvement_diagnostics.items():
        md_lines.append(
            f"- **`{slug}`**: `{info['improved_pair_count']}` improved pairs | eliminated fp16 violations: `{info['eliminated_fp16_violation_types']}` | "
            f"mean chars `{info['fp16_mean_chars']} -> {info['nf4_mean_chars']}` | mean lines `{info['fp16_mean_lines']} -> {info['nf4_mean_lines']}` | "
            f"nf4 truncation suspects in improved: `{info['nf4_truncation_suspects_in_improved']}`"
        )

    md_lines.extend([
        "",
        "## 3. Semantic/Syntax Degradation Error Patterns (Cat D & Cat E)",
        f"- **Cat D (`qwen25_3b / KV-STRICT`, fp16->nf4 degraded)**: `{dict(cat_d_patterns)}`",
        f"- **Cat E (`smollm2_1p7b / JSON-EXT`, fp16->nf4 degraded)**: `{dict(cat_e_patterns)}`",
    ])
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Paired Analysis] Done -> {OUT_JSON.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
