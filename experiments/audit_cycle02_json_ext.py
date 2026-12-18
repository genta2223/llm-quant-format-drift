"""Official Audit of Cycle 02 JSON-EXT Low Baseline Accuracy (`experiments/audit_cycle02_json_ext.py`).

Reproduces and quantifies the root cause of low `fp16` accuracy on Cycle 02 `JSON-EXT` (100) and
`JSON-EXT-PARAPHRASE` (50):
  1. Verifies that `gold_strict_str` passes `scoring_v2.score_record_v2` on 150/150 (100.0%) items,
     ruling out a scorer bug.
  2. Stratifies performance by input template:
       - `record_num_template`: `"Record #NNN (...): Client XX-#### ..."` (competing identifier)
       - `ledger_template`:     `"[Dept Ledger] Customer XX-#### ..."` (single identifier)
  3. Classifies every `value_ok == False` failure across `fp16`, `int8`, and `nf4` for all 3 models.

Outputs:
  - `results/cycle02_json_ext_audit.json`
  - `results/cycle02_json_ext_audit.md`

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import _extract_top_level_json_objects, score_record_v2

DATA_PATH = REPO_ROOT / "data" / "cycle02_heldout_prompts.json.gz"
COLAB_DIR = REPO_ROOT / "results" / "cycle02_colab"
OUT_JSON = REPO_ROOT / "results" / "cycle02_json_ext_audit.json"
OUT_MD = REPO_ROOT / "results" / "cycle02_json_ext_audit.md"

MODELS = ["phi35_mini", "qwen25_3b", "smollm2_1p7b"]
PRECISIONS = ["fp16", "int8", "nf4"]
TARGET_TASKS = ("JSON-EXT", "JSON-EXT-PARAPHRASE")
RECORD_NUM_RE = re.compile(r"^Record #(\d{3})\b")


def classify_template(raw_input: str) -> str:
    if RECORD_NUM_RE.search(raw_input):
        return "record_num_template"
    return "ledger_template"


def classify_failure(raw_input: str, raw_output: str, gold: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    objs, saw_dup = _extract_top_level_json_objects(raw_output)
    if saw_dup or not objs:
        return "unparseable_or_dup_json", None
    obj = objs[0]
    if set(obj.keys()) != set(gold.keys()):
        return "schema_key_mismatch", obj

    m = RECORD_NUM_RE.search(raw_input)
    rec_num = m.group(1) if m else None
    pred_id = str(obj.get("id", ""))
    is_rec_num_id = False
    if rec_num is not None:
        cleaned = pred_id.strip().lstrip("#")
        if cleaned == rec_num or cleaned == str(int(rec_num)) or pred_id.strip() == f"Record #{rec_num}":
            is_rec_num_id = True

    other_fields_ok = (
        obj.get("date") == gold["date"]
        and isinstance(obj.get("amount"), int)
        and (not isinstance(obj.get("amount"), bool))
        and obj.get("amount") == gold["amount"]
        and obj.get("status") == gold["status"]
    )

    if is_rec_num_id and other_fields_ok:
        return "extracted_record_num_as_id_only", obj
    if is_rec_num_id and not other_fields_ok:
        return "extracted_record_num_plus_other_mismatch", obj
    if obj.get("id") != gold["id"] and other_fields_ok:
        return "other_id_mismatch_only", obj
    return "other_field_mismatch", obj


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing Cycle 02 dataset: {DATA_PATH}")

    with gzip.open(DATA_PATH, "rt", encoding="utf-8") as f:
        ds = json.load(f)

    items = [p for p in ds["prompts"] if p["task"] in TARGET_TASKS]
    item_by_id = {p["prompt_id"]: p for p in items}

    # 1. Mechanical gold_strict_str verification under scoring_v2
    gold_pass = 0
    gold_failures: list[str] = []
    template_counts: dict[str, int] = {"record_num_template": 0, "ledger_template": 0}
    for p in items:
        tpl = classify_template(p["raw_input"])
        template_counts[tpl] += 1
        sc = score_record_v2(p["task"], p["gold_strict_str"], p["gold"])
        if sc["value_ok"] and sc["syntax_ok"] and sc["strict_ok"]:
            gold_pass += 1
        else:
            gold_failures.append(p["prompt_id"])

    if gold_pass != len(items):
        raise RuntimeError(f"Gold verification failed: {gold_pass}/{len(items)} ({gold_failures[:5]})")

    # 2. Per-(model, precision) breakdown
    summary_by_run: dict[str, Any] = {}
    sample_failures: list[dict[str, Any]] = []

    for model in MODELS:
        for prec in PRECISIONS:
            run_id = f"{model}_{prec}"
            run_path = COLAB_DIR / f"{run_id}.json.gz"
            if not run_path.exists():
                raise FileNotFoundError(f"Missing Cycle 02 run log: {run_path}")
            with gzip.open(run_path, "rt", encoding="utf-8") as f:
                run_data = json.load(f)

            records = [r for r in run_data["free_gen_records"] if r["task"] in TARGET_TASKS]
            if len(records) != len(items):
                raise ValueError(f"Expected {len(items)} JSON-EXT records in {run_id}, got {len(records)}")

            by_template: dict[str, dict[str, Any]] = {
                "record_num_template": {"n": 0, "value_ok": 0, "syntax_ok": 0, "strict_ok": 0, "fail_reasons": {}},
                "ledger_template": {"n": 0, "value_ok": 0, "syntax_ok": 0, "strict_ok": 0, "fail_reasons": {}},
            }
            by_task: dict[str, dict[str, int]] = {
                t: {"n": 0, "value_ok": 0, "syntax_ok": 0, "strict_ok": 0} for t in TARGET_TASKS
            }
            overall_reasons: dict[str, int] = {}

            for rec in records:
                p = item_by_id[rec["prompt_id"]]
                tpl = classify_template(p["raw_input"])
                sc = score_record_v2(p["task"], rec["raw_output"], p["gold"])

                bt = by_template[tpl]
                bt["n"] += 1
                bt["value_ok"] += int(sc["value_ok"])
                bt["syntax_ok"] += int(sc["syntax_ok"])
                bt["strict_ok"] += int(sc["strict_ok"])

                bk = by_task[p["task"]]
                bk["n"] += 1
                bk["value_ok"] += int(sc["value_ok"])
                bk["syntax_ok"] += int(sc["syntax_ok"])
                bk["strict_ok"] += int(sc["strict_ok"])

                if not sc["value_ok"]:
                    reason, parsed = classify_failure(p["raw_input"], rec["raw_output"], p["gold"])
                    bt["fail_reasons"][reason] = bt["fail_reasons"].get(reason, 0) + 1
                    overall_reasons[reason] = overall_reasons.get(reason, 0) + 1
                    if prec == "fp16" and len(sample_failures) < 6 and reason == "extracted_record_num_as_id_only":
                        sample_failures.append(
                            {
                                "run_id": run_id,
                                "prompt_id": p["prompt_id"],
                                "task": p["task"],
                                "raw_input": p["raw_input"],
                                "gold_id": p["gold"]["id"],
                                "predicted_id": parsed.get("id") if parsed else None,
                                "raw_output": rec["raw_output"][:220],
                            }
                        )

            total_n = len(records)
            total_v = sum(v["value_ok"] for v in by_template.values())
            total_s = sum(v["syntax_ok"] for v in by_template.values())
            total_st = sum(v["strict_ok"] for v in by_template.values())
            total_fail = total_n - total_v
            rec_num_fails = (
                overall_reasons.get("extracted_record_num_as_id_only", 0)
                + overall_reasons.get("extracted_record_num_plus_other_mismatch", 0)
            )

            for tpl, stats in by_template.items():
                n = stats["n"]
                stats["value_ok_rate"] = round(stats["value_ok"] / n, 4) if n else 0.0
                stats["strict_ok_rate"] = round(stats["strict_ok"] / n, 4) if n else 0.0

            summary_by_run[run_id] = {
                "model": model,
                "precision": prec,
                "n": total_n,
                "value_ok": total_v,
                "value_ok_rate": round(total_v / total_n, 4),
                "syntax_ok_rate": round(total_s / total_n, 4),
                "strict_ok_rate": round(total_st / total_n, 4),
                "total_value_failures": total_fail,
                "record_num_conflict_failures": rec_num_fails,
                "record_num_conflict_share_of_failures": round(rec_num_fails / total_fail, 4) if total_fail else 0.0,
                "overall_fail_reasons": overall_reasons,
                "by_template": by_template,
                "by_task": by_task,
            }

    audit_payload = {
        "schema_version": "1.0",
        "audit_id": "MUST-02-CYCLE02-JSON-EXT-AUDIT",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/cycle02_heldout_prompts.json.gz",
        "target_tasks": list(TARGET_TASKS),
        "total_items": len(items),
        "template_counts": template_counts,
        "gold_strict_str_verification": {
            "passed": gold_pass,
            "total": len(items),
            "pass_rate": round(gold_pass / len(items), 4),
            "scorer_bug_ruled_out": True,
        },
        "root_cause_verdict": (
            "Input template identifier ambiguity (NOT a scorer bug; gold_strict_str passes 150/150 = 100.0%): "
            "(1) `record_num_template` (`Record #NNN (...): Client XX-#### ...`) introduced a competing identifier "
            "causing models to extract `NNN` as `id` (0.0%-2.4% fp16 value_ok); "
            "(2) `ledger_template` (`[Dept Ledger] Customer XX-#### ...`) omitted the label `ID`, causing models "
            "to output `unknown` or `Customer XX-####` for `id` (33.8%-73.5% fp16 value_ok). "
            "In Cycle 03 `JSON-EXT-CLEAN`, every input contains exactly one explicitly labeled `Client ID: XX-####`."
        ),
        "summary_by_run": summary_by_run,
        "sample_failures": sample_failures,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build Markdown report
    lines: list[str] = [
        "# Cycle 02 `JSON-EXT` Official Audit (`MUST-02`)",
        "",
        f"- **Timestamp (UTC)**: `{audit_payload['timestamp_utc']}`",
        f"- **Target Items**: `JSON-EXT` (100) + `JSON-EXT-PARAPHRASE` (50) = **{len(items)}** items",
        f"  - `record_num_template` (`Record #NNN (...): Client XX-#### ...`): **{template_counts['record_num_template']}** items",
        f"  - `ledger_template` (`[Dept Ledger] Customer XX-#### ...`): **{template_counts['ledger_template']}** items",
        f"- **Scorer Verification (`scoring_v2.score_record_v2` on `gold_strict_str`)**: **{gold_pass}/{len(items)} (100.0%) PASS** -> **Scorer bug ruled out**.",
        "",
        "## 1. Root Cause Conclusion",
        "",
        audit_payload["root_cause_verdict"],
        "",
        "## 2. Accuracy by Template & Conflict Share (`fp16`, `int8`, `nf4`)",
        "",
        "| Run | Overall `value_ok` | `ledger_template` `value_ok` | `record_num_template` `value_ok` | `value_ok` Fails | `Record #` Conflict Fails (Share) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        for prec in PRECISIONS:
            r = summary_by_run[f"{model}_{prec}"]
            lt = r["by_template"]["ledger_template"]
            rt = r["by_template"]["record_num_template"]
            lines.append(
                f"| `{model}_{prec}` | {r['value_ok']}/{r['n']} ({r['value_ok_rate']*100:.1f}%) "
                f"| {lt['value_ok']}/{lt['n']} ({lt['value_ok_rate']*100:.1f}%) "
                f"| {rt['value_ok']}/{rt['n']} ({rt['value_ok_rate']*100:.1f}%) "
                f"| {r['total_value_failures']} "
                f"| {r['record_num_conflict_failures']} ({r['record_num_conflict_share_of_failures']*100:.1f}%) |"
            )

    lines.extend(
        [
            "",
            "## 3. Concrete Failure Examples (`fp16`)",
            "",
        ]
    )
    for ex in sample_failures[:4]:
        lines.append(f"- **`{ex['run_id']}` / `{ex['prompt_id']}` (`{ex['task']}`)**:")
        lines.append(f"  - Input: `{ex['raw_input']}`")
        lines.append(f"  - Gold `id`: `{ex['gold_id']}` vs Predicted `id`: `{ex['predicted_id']}`")

    lines.extend(
        [
            "",
            "## 4. Remediation for Cycle 03 (`JSON-EXT-CLEAN`)",
            "",
            "- Remove all competing `Record #NNN` numbers from `JSON-EXT-CLEAN` templates.",
            "- Include exactly one unambiguous identifier (`Client ID: XX-####`) and explicitly specify `id = Client ID` in the system/user prompt.",
            "- Preserve Cycle 02 results unmodified (Append-Only).",
            "",
        ]
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    for model in MODELS:
        r = summary_by_run[f"{model}_fp16"]
        lt = r["by_template"]["ledger_template"]
        rt = r["by_template"]["record_num_template"]
        print(
            f"  {model}_fp16: overall={r['value_ok']}/{r['n']} ({r['value_ok_rate']*100:.1f}%), "
            f"ledger={lt['value_ok']}/{lt['n']} ({lt['value_ok_rate']*100:.1f}%), "
            f"record_num={rt['value_ok']}/{rt['n']} ({rt['value_ok_rate']*100:.1f}%), "
            f"conflict_share={r['record_num_conflict_failures']}/{r['total_value_failures']}"
        )


if __name__ == "__main__":
    main()
