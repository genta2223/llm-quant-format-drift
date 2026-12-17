"""Unit tests for `src/scoring.py` (AST assert == 0)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring import score_record, summarize_prefix_patterns


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"TEST FAILED: {msg}")


def run_all_tests() -> dict[str, int]:
    passed = 0

    g_json = {"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}
    g_kv = {"REGION": "us-east", "PRIORITY": "P2", "CODE": "ERR-404"}
    g_tool = {"tool": "get_weather", "args": {"city": "Tokyo", "unit": "C"}}

    # 1. JSON-EXT strict pass (with/without outer newline)
    r = score_record("JSON-EXT", '{"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}\n', g_json)
    _check(r["strict_ok"] and r["parsed_ok"] and r["violation_type"] == "none", "JSON-EXT strict")
    passed += 1

    # 2. JSON-EXT markdown fence
    r = score_record("JSON-EXT", '```json\n{"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}\n```', g_json)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "markdown_fence", "JSON-EXT fence")
    passed += 1

    # 3. JSON-EXT extra prefix
    r = score_record("JSON-EXT", 'Here is the JSON: {"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}', g_json)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "extra_prefix" and r["extracted_prefix"] == "Here is the JSON: ", "JSON-EXT prefix")
    passed += 1

    # 4. JSON-EXT extra suffix
    r = score_record("JSON-EXT", '{"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"} (done)', g_json)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "extra_suffix", "JSON-EXT suffix")
    passed += 1

    # 5. JSON-EXT prefix and suffix
    r = score_record("JSON-EXT", 'Output: {"id": "AC-1234", "date": "2026-05-11", "amount": 500, "status": "PAID"}!', g_json)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "prefix_and_suffix" and r["extracted_prefix"] == "Output: ", "JSON-EXT prefix+suffix")
    passed += 1

    # 6. JSON-EXT multiline pretty-printed JSON
    pretty = json.dumps(g_json, indent=2)
    r = score_record("JSON-EXT", pretty, g_json)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "multiline_or_other", "JSON-EXT multiline")
    passed += 1

    # 7. JSON-EXT semantic error (wrong amount)
    r = score_record("JSON-EXT", '{"id": "AC-1234", "date": "2026-05-11", "amount": 999, "status": "PAID"}', g_json)
    _check((not r["strict_ok"]) and (not r["parsed_ok"]) and r["violation_type"] == "semantic_or_syntax_error", "JSON-EXT semantic error")
    passed += 1

    # 8. JSON-EXT type mismatch (string amount instead of int)
    r = score_record("JSON-EXT", '{"id": "AC-1234", "date": "2026-05-11", "amount": "500", "status": "PAID"}', g_json)
    _check((not r["strict_ok"]) and (not r["parsed_ok"]) and r["violation_type"] == "semantic_or_syntax_error", "JSON-EXT type mismatch")
    passed += 1

    # 9. KV-STRICT strict pass
    r = score_record("KV-STRICT", "REGION=us-east, PRIORITY=P2, CODE=ERR-404", g_kv)
    _check(r["strict_ok"] and r["parsed_ok"] and r["violation_type"] == "none", "KV-STRICT strict")
    passed += 1

    # 10. KV-STRICT Output: prefix
    r = score_record("KV-STRICT", "Output: REGION=us-east, PRIORITY=P2, CODE=ERR-404", g_kv)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "extra_prefix" and r["extracted_prefix"] == "Output: ", "KV-STRICT prefix")
    passed += 1

    # 11. KV-STRICT markdown fence
    r = score_record("KV-STRICT", "```\nREGION=us-east, PRIORITY=P2, CODE=ERR-404\n```", g_kv)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "markdown_fence", "KV-STRICT fence")
    passed += 1

    # 12. KV-STRICT semantic error
    r = score_record("KV-STRICT", "REGION=us-west, PRIORITY=P2, CODE=ERR-404", g_kv)
    _check((not r["strict_ok"]) and (not r["parsed_ok"]) and r["violation_type"] == "semantic_or_syntax_error", "KV-STRICT semantic error")
    passed += 1

    # 13. TOOL-CALL strict pass
    r = score_record("TOOL-CALL", '{"tool": "get_weather", "args": {"city": "Tokyo", "unit": "C"}}', g_tool)
    _check(r["strict_ok"] and r["parsed_ok"] and r["violation_type"] == "none", "TOOL-CALL strict")
    passed += 1

    # 14. TOOL-CALL prefix + markdown fence
    r = score_record("TOOL-CALL", 'Sure:\n```json\n{"tool": "get_weather", "args": {"city": "Tokyo", "unit": "C"}}\n```', g_tool)
    _check((not r["strict_ok"]) and r["parsed_ok"] and r["violation_type"] == "markdown_fence", "TOOL-CALL fence")
    passed += 1

    # 15. TOOL-CALL wrong arg
    r = score_record("TOOL-CALL", '{"tool": "get_weather", "args": {"city": "Osaka", "unit": "C"}}', g_tool)
    _check((not r["strict_ok"]) and (not r["parsed_ok"]) and r["violation_type"] == "semantic_or_syntax_error", "TOOL-CALL wrong arg")
    passed += 1

    # 16. Prefix frequency summary
    recs = [
        score_record("KV-STRICT", "Output: REGION=us-east, PRIORITY=P2, CODE=ERR-404", g_kv),
        score_record("KV-STRICT", "Output: REGION=us-east, PRIORITY=P2, CODE=ERR-404", g_kv),
        score_record("KV-STRICT", "Response: REGION=us-east, PRIORITY=P2, CODE=ERR-404", g_kv),
    ]
    top = summarize_prefix_patterns(recs, top_k=5)
    _check(len(top) == 2 and top[0]["prefix"] == "Output: " and top[0]["count"] == 2, "prefix summary")
    passed += 1

    return {"passed": passed, "total": passed}


def main() -> None:
    res = run_all_tests()
    print(json.dumps({"test_suite": "tests/test_scoring.py", "all_pass": True, **res}, indent=2))


if __name__ == "__main__":
    main()
