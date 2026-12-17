"""Cycle 01 Append-Only 3-Axis Re-Evaluation (`experiments/evaluate_cycle01_v2.py`).

Re-scores the immutable 7,200 Cycle 01 records using `src/scoring_v2.py` (`value_ok`, `syntax_ok`, `strict_ok`),
separating `delimiter_drop_drift` (`value_ok & !syntax_ok`) from `wrapper_or_verbosity_drift` (`syntax_ok & !strict_ok`).
Computes paired bootstrap 95% CIs (2,000 resamples, fixed seed), exact two-sided McNemar p-values,
and Holm-Bonferroni adjusted p-values strictly separated by shot (`K=0` family vs `K=4` family)
to avoid shared-item clustering between K=0 and K=4.

Outputs:
  - `results/cycle01_v2_evaluation.json`
  - `results/cycle01_v2_summary.md`

Strict invariant: CPU-only, AST assert == 0, append-only.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import score_record_v2

MANIFEST_PATH = REPO_ROOT / "experiments" / "cycle01_manifest.json"
DATASET_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"
COLAB_DIR = REPO_ROOT / "results" / "cycle01_colab"
OUT_JSON = REPO_ROOT / "results" / "cycle01_v2_evaluation.json"
OUT_MD = REPO_ROOT / "results" / "cycle01_v2_summary.md"

BOOT_N = 2000
BOOT_SEED = 20261218


def mcnemar_exact_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * numer / (2 ** n))


def paired_bootstrap_ci(diffs: list[int], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [lo, hi]


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pv) in enumerate(indexed):
        val = min(1.0, pv * (m - rank))
        if val > running_max:
            running_max = val
        adj[orig_idx] = running_max
    return adj


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as f:
        dataset = json.load(f)
    gold_by_id = {p["prompt_id"]: p for p in dataset["prompts"]}
    ordered_pids = [p["prompt_id"] for p in dataset["prompts"]]
    models = [m["slug"] for m in manifest["models"]]
    precisions = list(manifest["precisions"])
    tasks = list(manifest["tasks"])
    shots = [int(s) for s in manifest["shots"]]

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
                pmap[pid] = score_record_v2(g["task"], rec.get("raw_output", ""), g["gold"])
            scored_runs[rk] = pmap

    def _agg_3axis(pids: list[str], rmap: dict[str, dict[str, Any]]) -> dict[str, Any]:
        n = max(len(pids), 1)
        items = [rmap[p] for p in pids]
        v_acc = sum(1 for x in items if x["value_ok"]) / n
        sy_acc = sum(1 for x in items if x["syntax_ok"]) / n
        st_acc = sum(1 for x in items if x["strict_ok"]) / n
        cats = Counter(x["drift_category"] for x in items)
        return {
            "n": len(pids),
            "value_acc": v_acc,
            "syntax_acc": sy_acc,
            "strict_acc": st_acc,
            "delimiter_drop_rate": v_acc - sy_acc,
            "wrapper_drift_rate": sy_acc - st_acc,
            "drift_categories": dict(cats),
        }

    # Cell summary by (model, precision, shot, task)
    summary_by_shot: dict[str, Any] = {}
    for shot in shots:
        skey = f"K={shot}"
        summary_by_shot[skey] = {}
        for slug in models:
            summary_by_shot[skey][slug] = {}
            for prec in precisions:
                rmap = scored_runs[f"{slug}_{prec}"]
                summary_by_shot[skey][slug][prec] = {}
                for task in tasks:
                    pids = [p for p in ordered_pids if gold_by_id[p]["task"] == task and int(gold_by_id[p]["shot"]) == shot]
                    summary_by_shot[skey][slug][prec][task] = _agg_3axis(pids, rmap)

    # Paired comparisons separated by K=0 and K=4 with Holm-Bonferroni per (shot, axis) family
    paired_by_shot: dict[str, list[dict[str, Any]]] = {}
    axes = ("value_ok", "syntax_ok", "strict_ok")
    for shot in shots:
        skey = f"K={shot}"
        rows: list[dict[str, Any]] = []
        for slug in models:
            bmap = scored_runs[f"{slug}_fp16"]
            for comp_prec in ("int8", "nf4"):
                qmap = scored_runs[f"{slug}_{comp_prec}"]
                for task in tasks:
                    pids = [p for p in ordered_pids if gold_by_id[p]["task"] == task and int(gold_by_id[p]["shot"]) == shot]
                    row: dict[str, Any] = {
                        "shot": shot,
                        "model": slug,
                        "transition": f"fp16_to_{comp_prec}",
                        "task": task,
                        "n": len(pids),
                        "axes": {},
                    }
                    for ax_idx, ax in enumerate(axes):
                        diffs = [int(qmap[p][ax]) - int(bmap[p][ax]) for p in pids]
                        n10 = sum(1 for d in diffs if d == -1)
                        n01 = sum(1 for d in diffs if d == 1)
                        delta = (n01 - n10) / len(pids)
                        ci = paired_bootstrap_ci(diffs, BOOT_N, BOOT_SEED + shot * 100 + ax_idx)
                        pval = mcnemar_exact_two_sided(n10, n01)
                        row["axes"][ax] = {
                            "fp16_only_n10": n10,
                            "quant_only_n01": n01,
                            "net_delta": delta,
                            "boot_95_ci": ci,
                            "mcnemar_p": pval,
                        }
                    rows.append(row)

        # Apply Holm-Bonferroni within each (shot, axis) family (24 tests each)
        for ax in axes:
            raw_ps = [r["axes"][ax]["mcnemar_p"] for r in rows]
            adj_ps = holm_bonferroni(raw_ps)
            for r, ap in zip(rows, adj_ps):
                r["axes"][ax]["holm_p"] = ap
        paired_by_shot[skey] = rows

    payload = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 01 Scoring v2 (Append-Only 3-Axis)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_resamples": BOOT_N,
        "bootstrap_seed": BOOT_SEED,
        "summary_by_shot": summary_by_shot,
        "paired_by_shot": paired_by_shot,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render Markdown Summary (K=0 and K=4 strictly separated primary tables)
    md = [
        "# Cycle 01 Append-Only 3-Axis Re-Evaluation (`scoring_v2.py`)",
        "",
        "- **Append-Only**: Original Cycle 01 verdicts (`QFD-P02/P03 = FALSIFIED`) remain untouched.",
        "- **Axes**: `value_acc` (exact field values, rejecting conflicts/duplicate keys) >= `syntax_acc` (canonical comma/JSON syntax) >= `strict_acc` (zero wrappers/loops).",
        "- **Multiple Testing**: Holm-Bonferroni adjusted across 24 tests per `(shot, axis)` family; paired bootstrap 95% CI (`B=2000`, `seed=20261218`).",
        "",
    ]
    for shot in shots:
        skey = f"K={shot}"
        md.append(f"## Primary Table — `{skey}` (Independent 100-item Prompt Sets per Task)")
        md.append("| Model | Transition | Task | `value` Delta [95% CI] ($p_{\\mathrm{Holm}}$) | `syntax` Delta [95% CI] ($p_{\\mathrm{Holm}}$) | `strict` Delta [95% CI] ($p_{\\mathrm{Holm}}$) |")
        md.append("|---|---|---|---|---|---|")
        for r in paired_by_shot[skey]:
            v = r["axes"]["value_ok"]
            sy = r["axes"]["syntax_ok"]
            st = r["axes"]["strict_ok"]
            if v["mcnemar_p"] < 0.05 or sy["mcnemar_p"] < 0.05 or st["mcnemar_p"] < 0.05:
                md.append(
                    f"| `{r['model']}` | `{r['transition']}` | `{r['task']}` | "
                    f"`{v['net_delta']:+.2f}` `[{v['boot_95_ci'][0]:+.2f}, {v['boot_95_ci'][1]:+.2f}]` (`{v['holm_p']:.2e}`) | "
                    f"`{sy['net_delta']:+.2f}` `[{sy['boot_95_ci'][0]:+.2f}, {sy['boot_95_ci'][1]:+.2f}]` (`{sy['holm_p']:.2e}`) | "
                    f"`{st['net_delta']:+.2f}` `[{st['boot_95_ci'][0]:+.2f}, {st['boot_95_ci'][1]:+.2f}]` (`{st['holm_p']:.2e}`) |"
                )
        md.append("")

    # Cat D highlight
    q3_fp_k0 = summary_by_shot["K=0"]["qwen25_3b"]["fp16"]["KV-STRICT"]
    q3_nf_k0 = summary_by_shot["K=0"]["qwen25_3b"]["nf4"]["KV-STRICT"]
    md.extend([
        "## Cat D 3-Axis Resolution (`qwen25_3b / KV-STRICT / K=0`)",
        f"- **`fp16`**: `value_acc={q3_fp_k0['value_acc']:.4f}`, `syntax_acc={q3_fp_k0['syntax_acc']:.4f}`, `strict_acc={q3_fp_k0['strict_acc']:.4f}`, `delimiter_drop_rate={q3_fp_k0['delimiter_drop_rate']:.4f}`",
        f"- **`nf4`**: `value_acc={q3_nf_k0['value_acc']:.4f}`, `syntax_acc={q3_nf_k0['syntax_acc']:.4f}`, `strict_acc={q3_nf_k0['strict_acc']:.4f}`, `delimiter_drop_rate={q3_nf_k0['delimiter_drop_rate']:.4f}`",
    ])
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Cycle 01 v2 Eval] Done -> {OUT_JSON.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
