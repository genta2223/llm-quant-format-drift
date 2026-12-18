"""Automated Manuscript Number Verifier (`experiments/verify_paper_numbers.py`).

Mechanically cross-checks quantitative figures reported in `paper/main.tex` against the
authoritative single-source JSON artifacts in `results/`:
  - `results/cycle01_v2_evaluation.json`
  - `results/cycle02_json_ext_audit.json`
  - `results/cycle03_evaluation_results.json`
  - `results/paper_cpu_polish.json`

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = REPO_ROOT / "paper" / "main.tex"
C1V2_PATH = REPO_ROOT / "results" / "cycle01_v2_evaluation.json"
C2AUD_PATH = REPO_ROOT / "results" / "cycle02_json_ext_audit.json"
C3EV_PATH = REPO_ROOT / "results" / "cycle03_evaluation_results.json"
POLISH_PATH = REPO_ROOT / "results" / "paper_cpu_polish.json"


def _fmt_signed(val: float, digits: int = 4) -> str:
    return f"{val:+.{digits}f}"


def _fmt_pct(val: float, digits: int = 1) -> str:
    return f"{val * 100.0:.{digits}f}\\%"


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    c1v2 = json.loads(C1V2_PATH.read_text(encoding="utf-8"))
    c2aud = json.loads(C2AUD_PATH.read_text(encoding="utf-8"))
    c3ev = json.loads(C3EV_PATH.read_text(encoding="utf-8"))
    polish = json.loads(POLISH_PATH.read_text(encoding="utf-8"))

    # Locate Cycle 01 v2 phi35_mini K=0 fp16_to_nf4 TOOL-CALL & JSON-EXT
    c1_k0 = {
        (r["model"], r["transition"], r["task"]): r["axes"]["strict_ok"]
        for r in c1v2["paired_by_shot"]["K=0"]
    }
    phi_c1_tool = c1_k0[("phi35_mini", "fp16_to_nf4", "TOOL-CALL")]
    phi_c1_json = c1_k0[("phi35_mini", "fp16_to_nf4", "JSON-EXT")]

    v3 = c3ev["verdicts"]
    did = v3["QFD3-P02"]["did_table"]
    bvc = v3["QFD3-P03"]["boundary_vs_control"]

    a1 = polish["audit_1_raw_log_integrity"]
    a2 = polish["audit_2_statistical_validation"]
    a3 = polish["audit_3_saturation_analysis"]
    a4 = polish["audit_4_fp4_error_decomposition"]
    p04_map = {c["cell_key"]: c for c in a2["p04_holm_cells"]}
    qd = a2["qwen25_3b_fp4_json_ext_outlier_diagnostic"]

    checks: list[tuple[str, str, Any]] = [
        # Cycle 01 v2
        ("C1_v2_phi35_K0_TOOL_delta_strict", _fmt_signed(phi_c1_tool["net_delta"], 2), phi_c1_tool["net_delta"]),
        ("C1_v2_phi35_K0_TOOL_ci_low", _fmt_signed(phi_c1_tool["boot_95_ci"][0], 2), phi_c1_tool["boot_95_ci"][0]),
        ("C1_v2_phi35_K0_TOOL_ci_high", _fmt_signed(phi_c1_tool["boot_95_ci"][1], 2), phi_c1_tool["boot_95_ci"][1]),
        ("C1_v2_phi35_K0_JSON_delta_strict", _fmt_signed(phi_c1_json["net_delta"], 2), phi_c1_json["net_delta"]),
        # Cycle 02 JSON-EXT audit
        ("C2_gold_verified_150_150", f"{c2aud['gold_strict_str_verification']['passed']}/{c2aud['gold_strict_str_verification']['total']}", c2aud["gold_strict_str_verification"]["passed"]),
        # Cycle 03 Exp A DiD
        ("C3_DiD_nf4_JSON", _fmt_signed(did["nf4"]["JSON-EXT-CLEAN"]["did_mean"]), did["nf4"]["JSON-EXT-CLEAN"]["did_mean"]),
        ("C3_DiD_nf4_TOOL", _fmt_signed(did["nf4"]["TOOL-CALL-CLEAN"]["did_mean"]), did["nf4"]["TOOL-CALL-CLEAN"]["did_mean"]),
        ("C3_DiD_int8_TOOL", _fmt_signed(did["int8"]["TOOL-CALL-CLEAN"]["did_mean"]), did["int8"]["TOOL-CALL-CLEAN"]["did_mean"]),
        ("C3_DiD_int8_JSON", _fmt_signed(did["int8"]["JSON-EXT-CLEAN"]["did_mean"]), did["int8"]["JSON-EXT-CLEAN"]["did_mean"]),
        ("C3_DiD_fp4_JSON", _fmt_signed(did["fp4"]["JSON-EXT-CLEAN"]["did_mean"]), did["fp4"]["JSON-EXT-CLEAN"]["did_mean"]),
        # Cycle 03 Exp B Boundary vs Control |Delta P|
        ("C3_BVC_nf4_phi35", _fmt_signed(bvc["nf4"]["phi35_mini"]["diff_boundary_minus_control"]), bvc["nf4"]["phi35_mini"]["diff_boundary_minus_control"]),
        ("C3_BVC_nf4_qwen3b", _fmt_signed(bvc["nf4"]["qwen25_3b"]["diff_boundary_minus_control"]), bvc["nf4"]["qwen25_3b"]["diff_boundary_minus_control"]),
        ("C3_BVC_nf4_qwen7b", _fmt_signed(bvc["nf4"]["qwen25_7b"]["diff_boundary_minus_control"]), bvc["nf4"]["qwen25_7b"]["diff_boundary_minus_control"]),
        ("C3_BVC_fp4_qwen3b", _fmt_signed(bvc["fp4"]["qwen25_3b"]["diff_boundary_minus_control"]), bvc["fp4"]["qwen25_3b"]["diff_boundary_minus_control"]),
        ("C3_BVC_fp4_qwen7b", _fmt_signed(bvc["fp4"]["qwen25_7b"]["diff_boundary_minus_control"]), bvc["fp4"]["qwen25_7b"]["diff_boundary_minus_control"]),
        # Cycle 03 P03 Permutation Holm p & Wilcoxon z
        ("C3_P03_nf4_qwen3b_holm_perm_p", f"{a2['p03_null_tests']['nf4']['qwen25_3b']['holm_p_perm_one_sided']:.4f}", a2["p03_null_tests"]["nf4"]["qwen25_3b"]["holm_p_perm_one_sided"]),
        ("C3_P03_nf4_phi35_wilcoxon_z", f"{a2['p03_null_tests']['nf4']['phi35_mini']['wilcoxon']['z']:+.2f}", a2["p03_null_tests"]["nf4"]["phi35_mini"]["wilcoxon"]["z"]),
        ("C3_P03_fp4_qwen3b_wilcoxon_z", f"{a2['p03_null_tests']['fp4']['qwen25_3b']['wilcoxon']['z']:+.2f}", a2["p03_null_tests"]["fp4"]["qwen25_3b"]["wilcoxon"]["z"]),
        # Cycle 03 P04 Correlations & Holm p
        ("C3_P04_qwen3b_fp16_KV_r", _fmt_signed(p04_map["qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]), p04_map["qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]),
        ("C3_P04_qwen3b_fp16_KV_rho", _fmt_signed(p04_map["qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN"]["spearman_rho"]), p04_map["qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN"]["spearman_rho"]),
        ("C3_P04_qwen3b_nf4_KV_r", _fmt_signed(p04_map["qwen25_3b_nf4_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]), p04_map["qwen25_3b_nf4_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]),
        ("C3_P04_qwen3b_fp4_JSON_r", _fmt_signed(p04_map["qwen25_3b_fp4_proper_eos:JSON-EXT-CLEAN"]["point_biserial_r"]), p04_map["qwen25_3b_fp4_proper_eos:JSON-EXT-CLEAN"]["point_biserial_r"]),
        ("C3_P04_qwen3b_fp4_JSON_rho", _fmt_signed(p04_map["qwen25_3b_fp4_proper_eos:JSON-EXT-CLEAN"]["spearman_rho"]), p04_map["qwen25_3b_fp4_proper_eos:JSON-EXT-CLEAN"]["spearman_rho"]),
        ("C3_P04_phi35_fp4_JSON_r", _fmt_signed(p04_map["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["point_biserial_r"]), p04_map["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["point_biserial_r"]),
        ("C3_P04_qwen7b_nf4_KV_r", _fmt_signed(p04_map["qwen25_7b_nf4_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]), p04_map["qwen25_7b_nf4_proper_eos:KV-STRICT-CLEAN"]["point_biserial_r"]),
        ("C3_P04_holm_p_0007", f"{p04_map['qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN']['holm_p_r']:.4f}", p04_map["qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN"]["holm_p_r"]),
        # Outlier diagnostic
        ("C3_outlier_lt09_count", str(qd["count_lt_0_9"]), qd["count_lt_0_9"]),
        ("C3_outlier_excl_pearson", _fmt_signed(qd["excluding_lt_0_9_pearson_r"]), qd["excluding_lt_0_9_pearson_r"]),
        # Saturation rates
        ("C3_sat_qwen7b_ALL_boundary", _fmt_pct(a3["qwen25_7b"]["ALL"]["boundary"]["sat_ge_0_99"]), a3["qwen25_7b"]["ALL"]["boundary"]["sat_ge_0_99"]),
        ("C3_sat_phi35_ALL_boundary", _fmt_pct(a3["phi35_mini"]["ALL"]["boundary"]["sat_ge_0_99"]), a3["phi35_mini"]["ALL"]["boundary"]["sat_ge_0_99"]),
        ("C3_sat_qwen3b_KV_boundary", _fmt_pct(a3["qwen25_3b"]["KV-STRICT-CLEAN"]["boundary"]["sat_ge_0_99"]), a3["qwen25_3b"]["KV-STRICT-CLEAN"]["boundary"]["sat_ge_0_99"]),
        # FP4 semantic decomposition
        ("C3_fp4_phi35_JSON_sem_fail", str(a4["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["categories"]["semantic_or_syntax_failure"]["count"]), a4["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["categories"]["semantic_or_syntax_failure"]["count"]),
        ("C3_fp4_phi35_JSON_date_mismatch", str(a4["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["field_mismatch_counts"]["date_mismatch"]), a4["phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN"]["field_mismatch_counts"]["date_mismatch"]),
        # Raw log integrity
        ("Raw_log_integrity_35_35", f"{a1['pass_count']}/{a1['total_files_checked']}", a1["pass_count"]),
    ]

    failed: list[str] = []
    for name, expected_str, raw_val in checks:
        if expected_str not in tex:
            failed.append(f"{name}: expected '{expected_str}' (raw={raw_val}) not found in paper/main.tex")
        else:
            print(f"  [PASS] {name:34s} -> {expected_str}")

    if failed:
        for msg in failed:
            print(f"  [FAIL] {msg}")
        raise RuntimeError(f"Paper number verification failed ({len(failed)}/{len(checks)} mismatches).")

    print(f"\nALL_NUMBERS_VERIFIED: PASS ({len(checks)}/{len(checks)} items matched single-source JSONs)")


if __name__ == "__main__":
    main()
