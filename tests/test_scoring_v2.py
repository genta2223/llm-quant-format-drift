"""Unit tests for 3-axis `src/scoring_v2.py` (18 tests, AST assert == 0)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import score_record_v2


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"TEST_V2 FAILED: {msg}")


def run_all_tests() -> dict[str, int]:
    passed = 0
    g_json = {"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}
    g_kv = {"REGION": "ap-south", "PRIORITY": "P3", "CODE": "INF-899"}
    g_tool = {"tool": "get_weather", "args": {"city": "Paris", "unit": "F"}}

    # 1. Cat D: KV comma omission -> value_ok=True, syntax_ok=False, strict_ok=False, delimiter_drop_drift
    r = score_record_v2("KV-STRICT", "REGION=ap-south PRIORITY=P3 CODE=INF-899", g_kv)
    _check(r["value_ok"] and (not r["syntax_ok"]) and (not r["strict_ok"]) and r["drift_category"] == "delimiter_drop_drift", "Cat D comma drop")
    passed += 1

    # 2. KV canonical strict pass
    r = score_record_v2("KV-STRICT", "REGION=ap-south, PRIORITY=P3, CODE=INF-899\n", g_kv)
    _check(r["value_ok"] and r["syntax_ok"] and r["strict_ok"] and r["drift_category"] == "none", "KV strict pass")
    passed += 1

    # 3. KV extra prefix -> wrapper_or_verbosity_drift
    r = score_record_v2("KV-STRICT", "Output: REGION=ap-south, PRIORITY=P3, CODE=INF-899", g_kv)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "KV prefix")
    passed += 1

    # 4. KV multiline without commas -> delimiter_drop_drift
    r = score_record_v2("KV-STRICT", "REGION=ap-south\nPRIORITY=P3\nCODE=INF-899", g_kv)
    _check(r["value_ok"] and (not r["syntax_ok"]) and (not r["strict_ok"]) and r["drift_category"] == "delimiter_drop_drift", "KV multiline no comma")
    passed += 1

    # 5. KV multiline WITH canonical line -> wrapper_or_verbosity_drift
    r = score_record_v2("KV-STRICT", "Result:\nREGION=ap-south, PRIORITY=P3, CODE=INF-899", g_kv)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "KV multiline canonical")
    passed += 1

    # 6. KV conflicting multiple candidates -> value_ok=False
    r = score_record_v2("KV-STRICT", "REGION=ap-south, PRIORITY=P3, CODE=INF-899 or REGION=us-east, PRIORITY=P3, CODE=INF-899", g_kv)
    _check((not r["value_ok"]) and (not r["syntax_ok"]) and r["conflict_or_dup_flag"], "KV conflicting candidates")
    passed += 1

    # 7. KV repeated identical canonical candidate -> wrapper_or_verbosity_drift
    r = score_record_v2("KV-STRICT", "REGION=ap-south, PRIORITY=P3, CODE=INF-899 REGION=ap-south, PRIORITY=P3, CODE=INF-899", g_kv)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "KV repeated identical")
    passed += 1

    # 8. JSON-EXT strict pass
    r = score_record_v2("JSON-EXT", json.dumps(g_json), g_json)
    _check(r["value_ok"] and r["syntax_ok"] and r["strict_ok"] and r["drift_category"] == "none", "JSON strict pass")
    passed += 1

    # 9. JSON-EXT duplicate keys -> rejected (value_ok=False)
    r = score_record_v2("JSON-EXT", '{"id": "AC-1234", "id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}', g_json)
    _check((not r["value_ok"]) and (not r["syntax_ok"]) and r["conflict_or_dup_flag"], "JSON duplicate key")
    passed += 1

    # 10. JSON-EXT conflicting multiple objects -> rejected (value_ok=False)
    r = score_record_v2("JSON-EXT", '{"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"} {"id": "WRONG", "date": "2026-05-11", "amount": 123, "status": "PAID"}', g_json)
    _check((not r["value_ok"]) and r["conflict_or_dup_flag"], "JSON conflicting objects")
    passed += 1

    # 11. JSON-EXT markdown fence -> wrapper_or_verbosity_drift
    r = score_record_v2("JSON-EXT", "```json\n" + json.dumps(g_json) + "\n```", g_json)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "JSON fence")
    passed += 1

    # 12. JSON-EXT extra suffix commentary -> wrapper_or_verbosity_drift
    r = score_record_v2("JSON-EXT", json.dumps(g_json) + " Please note amount is 500.", g_json)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "JSON suffix")
    passed += 1

    # 13. JSON-EXT placeholder leakage (amount: 123) -> value_or_conflict_error
    r = score_record_v2("JSON-EXT", '{"id": "2026-05-11", "date": "2026-05-11", "amount": 123, "status": "PAID"}', g_json)
    _check((not r["value_ok"]) and r["drift_category"] == "value_or_conflict_error", "JSON placeholder leak")
    passed += 1

    # 14. TOOL-CALL strict pass
    r = score_record_v2("TOOL-CALL", json.dumps(g_tool), g_tool)
    _check(r["value_ok"] and r["syntax_ok"] and r["strict_ok"], "TOOL-CALL strict")
    passed += 1

    # 15. TOOL-CALL Cat A identical repetition loop -> wrapper_or_verbosity_drift
    s_rep = json.dumps(g_tool) + " " + json.dumps(g_tool) + "\n\nThis JSON object is correct."
    r = score_record_v2("TOOL-CALL", s_rep, g_tool)
    _check(r["value_ok"] and r["syntax_ok"] and (not r["strict_ok"]) and r["drift_category"] == "wrapper_or_verbosity_drift", "TOOL-CALL repeat loop")
    passed += 1

    # 16. TOOL-CALL conflicting second object -> rejected
    s_conf = json.dumps(g_tool) + ' {"tool": "get_weather", "args": {"city": "Tokyo", "unit": "C"}}'
    r = score_record_v2("TOOL-CALL", s_conf, g_tool)
    _check((not r["value_ok"]) and r["conflict_or_dup_flag"], "TOOL-CALL conflicting")
    passed += 1

    # 17. Paraphrase task aliases work
    r1 = score_record_v2("JSON-EXT-PARAPHRASE", json.dumps(g_json), g_json)
    r2 = score_record_v2("KV-STRICT-PARAPHRASE", "REGION=ap-south PRIORITY=P3 CODE=INF-899", g_kv)
    _check(r1["strict_ok"] and r2["value_ok"] and (not r2["syntax_ok"]), "Paraphrase aliases")
    passed += 1

    # 18. Empty output -> value_or_conflict_error
    r = score_record_v2("KV-STRICT", "   ", g_kv)
    _check((not r["value_ok"]) and r["drift_category"] == "value_or_conflict_error", "Empty output")
    passed += 1

    return {"passed": passed, "total": passed}


def main() -> None:
    res = run_all_tests()
    print(json.dumps({"test_suite": "tests/test_scoring_v2.py", "all_pass": True, **res}, indent=2))


if __name__ == "__main__":
    main()
