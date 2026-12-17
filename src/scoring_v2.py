"""3-Axis Symmetric Scoring Module v2 (`src/scoring_v2.py`) — Append-Only Companion to `src/scoring.py`.

Evaluates every task (`JSON-EXT`, `KV-STRICT`, `TOOL-CALL`, plus Cycle 02 `-PARAPHRASE` variants)
along three nested axes:
  1. `value_ok`  : All target field values match `gold` (tolerating missing KV comma delimiters,
                   while rejecting conflicting multiple candidates or duplicate JSON keys).
  2. `syntax_ok` : `value_ok == True` AND the extracted payload satisfies canonical syntax
                   (valid duplicate-free JSON, or canonical comma-delimited `REGION=..., PRIORITY=..., CODE=...`).
  3. `strict_ok` : `syntax_ok == True` AND the entire output (stripping only outer newlines)
                   contains zero prefixes, suffixes, markdown fences, repetitions, or extra lines.

Cleanly separates pure format drift into two distinct mechanisms:
  - `delimiter_drop_drift`      : `value_ok and (not syntax_ok)`  (e.g., Cat D comma omission)
  - `wrapper_or_verbosity_drift`: `syntax_ok and (not strict_ok)` (e.g., Cat A/B/C loops, fences, prefixes)
  - `value_or_conflict_error`   : `not value_ok`
  - `none`                      : `strict_ok`

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

import json
import re
from typing import Any

KV_STRICT_RE = re.compile(
    r"^REGION=([a-z]+-[a-z]+), PRIORITY=(P[1-4]), CODE=([A-Z]{3}-\d{3})$"
)
KV_CANONICAL_SEARCH_RE = re.compile(
    r"REGION=([a-z]+-[a-z]+), PRIORITY=(P[1-4]), CODE=([A-Z]{3}-\d{3})"
)
KV_REGION_RE = re.compile(r"\bREGION\s*=\s*([a-z]+-[a-z]+)\b")
KV_PRIORITY_RE = re.compile(r"\bPRIORITY\s*=\s*(P[1-4])\b")
KV_CODE_RE = re.compile(r"\bCODE\s*=\s*([A-Z]{3}-\d{3})\b")


def _normalize_task(task: str) -> str:
    if task in ("JSON-EXT", "JSON-EXT-PARAPHRASE"):
        return "JSON-EXT"
    if task in ("KV-STRICT", "KV-STRICT-PARAPHRASE"):
        return "KV-STRICT"
    if task == "TOOL-CALL":
        return "TOOL-CALL"
    raise ValueError(f"Unsupported task: {task}")


def _exact_value_match(pred: Any, gold: Any) -> bool:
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


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def _extract_top_level_json_objects(text: str) -> tuple[list[dict[str, Any]], bool]:
    """Extract all non-overlapping top-level JSON objects; flag duplicate keys."""
    decoder = json.JSONDecoder(object_pairs_hook=_no_dup_pairs_hook)
    objs: list[dict[str, Any]] = []
    saw_dup_key = False
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except ValueError as exc:
            if "Duplicate JSON key" in str(exc):
                saw_dup_key = True
            idx = pos + 1
        except Exception:
            idx = pos + 1
    return objs, saw_dup_key


def score_record_v2(task: str, raw_output: str, gold: dict[str, Any]) -> dict[str, Any]:
    """3-axis symmetric scorer (`value_ok`, `syntax_ok`, `strict_ok`)."""
    norm_task = _normalize_task(task)
    raw = "" if raw_output is None else str(raw_output)
    s = raw.strip("\r\n")

    if norm_task in ("JSON-EXT", "TOOL-CALL"):
        objs, saw_dup_key = _extract_top_level_json_objects(raw)
        if saw_dup_key or not objs:
            return {
                "value_ok": False,
                "syntax_ok": False,
                "strict_ok": False,
                "drift_category": "value_or_conflict_error",
                "conflict_or_dup_flag": saw_dup_key,
            }
        # Reject if any extracted top-level JSON object conflicts with `gold`
        all_match = all(_exact_value_match(obj, gold) for obj in objs)
        if not all_match:
            return {
                "value_ok": False,
                "syntax_ok": False,
                "strict_ok": False,
                "drift_category": "value_or_conflict_error",
                "conflict_or_dup_flag": len(objs) > 1,
            }
        value_ok = True
        syntax_ok = True
        strict_ok = False
        if s and ("\n" not in s) and ("\r" not in s) and ("```" not in s) and s.startswith("{") and s.endswith("}"):
            try:
                strict_obj = json.loads(s, object_pairs_hook=_no_dup_pairs_hook)
                strict_ok = isinstance(strict_obj, dict) and _exact_value_match(strict_obj, gold)
            except Exception:
                strict_ok = False
        cat = "none" if strict_ok else "wrapper_or_verbosity_drift"
        return {
            "value_ok": value_ok,
            "syntax_ok": syntax_ok,
            "strict_ok": strict_ok,
            "drift_category": cat,
            "conflict_or_dup_flag": False,
        }

    # KV-STRICT
    regs = KV_REGION_RE.findall(raw)
    prios = KV_PRIORITY_RE.findall(raw)
    codes = KV_CODE_RE.findall(raw)
    if (not regs) or (not prios) or (not codes):
        return {
            "value_ok": False,
            "syntax_ok": False,
            "strict_ok": False,
            "drift_category": "value_or_conflict_error",
            "conflict_or_dup_flag": False,
        }
    # Reject conflicting multiple candidates for any field
    if len(set(regs)) > 1 or len(set(prios)) > 1 or len(set(codes)) > 1:
        return {
            "value_ok": False,
            "syntax_ok": False,
            "strict_ok": False,
            "drift_category": "value_or_conflict_error",
            "conflict_or_dup_flag": True,
        }
    pred = {"REGION": regs[0], "PRIORITY": prios[0], "CODE": codes[0]}
    if not _exact_value_match(pred, gold):
        return {
            "value_ok": False,
            "syntax_ok": False,
            "strict_ok": False,
            "drift_category": "value_or_conflict_error",
            "conflict_or_dup_flag": False,
        }

    value_ok = True
    m_can = KV_CANONICAL_SEARCH_RE.search(raw)
    syntax_ok = bool(
        m_can is not None
        and _exact_value_match({"REGION": m_can.group(1), "PRIORITY": m_can.group(2), "CODE": m_can.group(3)}, gold)
    )
    strict_ok = bool(
        syntax_ok
        and s
        and ("\n" not in s)
        and ("\r" not in s)
        and ("```" not in s)
        and (KV_STRICT_RE.match(s) is not None)
    )
    if strict_ok:
        cat = "none"
    elif syntax_ok:
        cat = "wrapper_or_verbosity_drift"
    else:
        cat = "delimiter_drop_drift"
    return {
        "value_ok": value_ok,
        "syntax_ok": syntax_ok,
        "strict_ok": strict_ok,
        "drift_category": cat,
        "conflict_or_dup_flag": False,
    }
