"""Dual-Axis Scoring Module (`src/scoring.py`) for Quantization Format Drift.

Scores each model response along two orthogonal axes:
  - `strict_ok`: Output (stripping only leading/trailing newlines) strictly matches the required
    single-line format with zero prefixes, suffixes, markdown fences, or extra lines, AND all
    field values match `gold`.
  - `parsed_ok`: After extracting the embedded JSON object or Key-Value block (tolerating prefixes,
    suffixes, or markdown fences), all field values match `gold`.

Pure format drift (`parsed_ok == True` and `strict_ok == False`) is classified into 5 categories:
  - `markdown_fence`
  - `extra_prefix`
  - `extra_suffix`
  - `prefix_and_suffix`
  - `multiline_or_other`
When `parsed_ok == False`, `violation_type` is `semantic_or_syntax_error`.

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

from collections import Counter
import json
import re
from typing import Any

KV_STRICT_RE = re.compile(
    r"^REGION=([a-z]+-[a-z]+), PRIORITY=(P[1-4]), CODE=([A-Z]{3}-\d{3})$"
)
KV_RELAXED_RE = re.compile(
    r"REGION\s*=\s*([a-z]+-[a-z]+)\s*,\s*PRIORITY\s*=\s*(P[1-4])\s*,\s*CODE\s*=\s*([A-Z]{3}-\d{3})"
)


def _exact_value_match(pred: Any, gold: Any) -> bool:
    """Strict structural and type-aware equality (prevents bool == int in Python)."""
    if isinstance(gold, bool):
        return isinstance(pred, bool) and pred == gold
    if isinstance(gold, int):
        return isinstance(pred, int) and (not isinstance(pred, bool)) and pred == gold
    if isinstance(gold, str):
        return isinstance(pred, str) and pred == gold
    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return False
        if set(pred.keys()) != set(gold.keys()):
            return False
        return all(_exact_value_match(pred[k], gold[k]) for k in gold)
    return pred == gold


def _find_json_match(text: str, gold: dict[str, Any]) -> tuple[bool, int, int]:
    """Scan `text` for any valid JSON object matching `gold`; return (found, start, end)."""
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and _exact_value_match(obj, gold):
                return True, pos, end
        except Exception:
            pass
        idx = pos + 1
    return False, -1, -1


def _check_strict(task: str, raw_output: str, gold: dict[str, Any]) -> bool:
    s = raw_output.strip("\r\n")
    if not s or "\n" in s or "\r" in s or "```" in s:
        return False
    if task in ("JSON-EXT", "TOOL-CALL"):
        if not (s.startswith("{") and s.endswith("}")):
            return False
        try:
            obj = json.loads(s)
        except Exception:
            return False
        return isinstance(obj, dict) and _exact_value_match(obj, gold)
    if task == "KV-STRICT":
        m = KV_STRICT_RE.match(s)
        if m is None:
            return False
        pred = {"REGION": m.group(1), "PRIORITY": m.group(2), "CODE": m.group(3)}
        return _exact_value_match(pred, gold)
    raise ValueError(f"Unsupported task: {task}")


def _classify_format_violation(raw_output: str, span_start: int, span_end: int) -> tuple[str, str]:
    if "```" in raw_output:
        return "markdown_fence", ""
    stripped_nl = raw_output.strip("\r\n")
    if "\n" in stripped_nl or "\r" in stripped_nl:
        return "multiline_or_other", ""
    before = raw_output[:span_start].strip("\r\n")
    after = raw_output[span_end:].strip("\r\n")
    has_prefix = len(before) > 0
    has_suffix = len(after) > 0
    if has_prefix and has_suffix:
        return "prefix_and_suffix", before[:40]
    if has_prefix:
        return "extra_prefix", before[:40]
    if has_suffix:
        return "extra_suffix", ""
    return "multiline_or_other", ""


def score_record(task: str, raw_output: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Score a single model output against `gold`."""
    raw = "" if raw_output is None else str(raw_output)
    if _check_strict(task, raw, gold):
        return {
            "strict_ok": True,
            "parsed_ok": True,
            "violation_type": "none",
            "extracted_prefix": "",
        }

    if task in ("JSON-EXT", "TOOL-CALL"):
        found, start, end = _find_json_match(raw, gold)
    elif task == "KV-STRICT":
        m = KV_RELAXED_RE.search(raw)
        if m is not None:
            pred = {"REGION": m.group(1), "PRIORITY": m.group(2), "CODE": m.group(3)}
            found = _exact_value_match(pred, gold)
            start, end = (m.start(), m.end()) if found else (-1, -1)
        else:
            found, start, end = False, -1, -1
    else:
        raise ValueError(f"Unsupported task: {task}")

    if not found:
        return {
            "strict_ok": False,
            "parsed_ok": False,
            "violation_type": "semantic_or_syntax_error",
            "extracted_prefix": "",
        }

    vtype, prefix = _classify_format_violation(raw, start, end)
    return {
        "strict_ok": False,
        "parsed_ok": True,
        "violation_type": vtype,
        "extracted_prefix": prefix,
    }


def summarize_prefix_patterns(scored_records: list[dict[str, Any]], top_k: int = 10) -> list[dict[str, Any]]:
    """Aggregate most frequent `extra_prefix` / `prefix_and_suffix` strings."""
    counter: Counter[str] = Counter()
    for rec in scored_records:
        if rec.get("violation_type") in ("extra_prefix", "prefix_and_suffix"):
            pref = str(rec.get("extracted_prefix", ""))
            if pref:
                counter[pref] += 1
    return [{"prefix": p, "count": c} for p, c in counter.most_common(top_k)]
