# Pre-Publication CPU Polish Report (`llm-quant-format-drift`, Commit 9)

- **Timestamp (UTC)**: `2026-12-18T00:32:53.996085+00:00`
- **Permutation Resamples (`B`)**: `10000` (`seed=20261220`)

## 1. Raw Log Integrity Verification (All 35 `.json.gz` Runs Across Cycles 01–03)

- **Total Files Checked**: **35** (`{'Cycle 01': 12, 'Cycle 02': 9, 'Cycle 03': 14}`)
- **Result**: **35/35 PASS** (`all_pass=True`, 0 duplicates, 0 missing IDs, 0 extra IDs, 100% `pinned_revision` & `dataset_sha256` match).

## 2. Statistical Test Validation (`QFD3-P03` Null-Hypothesis Tests & `QFD3-P04` Holm Correction)

### 2.1 `QFD3-P03`: Paired Sign-Flip Permutation (`B=10,000`) & Wilcoxon Signed-Rank

| Quant | Model | Diff (B−C) | Perm `p` (1-sided) | Holm Perm `p` (1-sided) | Perm `p` (2-sided) | Wilcoxon `z` | Holm Wilcoxon `p` (2-sided) |
|---|---|---:|---:|---:|---:|---:|---:|
| `nf4` | `phi35_mini` | +0.0023 | 0.0001 | **0.0003** | 0.0001 | +13.01 | 0.000000 |
| `nf4` | `qwen25_3b` | +0.0679 | 0.0001 | **0.0003** | 0.0001 | +6.77 | 0.000000 |
| `nf4` | `qwen25_7b` | -0.0817 | 1.0000 | **1.0000** | 0.0001 | -8.38 | 0.000000 |
| `fp4` | `phi35_mini` | +0.0023 | 0.0001 | **0.0003** | 0.0001 | +13.60 | 0.000000 |
| `fp4` | `qwen25_3b` | +0.1476 | 0.0001 | **0.0003** | 0.0001 | +14.73 | 0.000000 |
| `fp4` | `qwen25_7b` | -0.0391 | 1.0000 | **1.0000** | 0.0001 | -9.17 | 0.000000 |

### 2.2 `QFD3-P04`: Permutation Tests & 7-Cell Holm-Bonferroni Correction

| Cell | Pass/Fail | Pearson `r` | Perm `p(r)` | Holm `p(r)` | Spearman `ρ` | Perm `p(ρ)` | Holm `p(ρ)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN` | 34/66 | -0.5916 | 0.0001 | **0.0007** | -0.6370 | 0.0001 | **0.0007** |
| `phi35_mini_fp4_proper_eos:KV-STRICT-CLEAN` | 87/13 | -0.1090 | 0.2568 | **0.4981** | -0.1191 | 0.2404 | **0.2404** |
| `qwen25_3b_fp16_proper_eos:KV-STRICT-CLEAN` | 39/61 | +0.9506 | 0.0001 | **0.0007** | +0.8448 | 0.0001 | **0.0007** |
| `qwen25_3b_nf4_proper_eos:KV-STRICT-CLEAN` | 21/79 | +0.7469 | 0.0001 | **0.0007** | +0.6366 | 0.0001 | **0.0007** |
| `qwen25_3b_fp4_proper_eos:JSON-EXT-CLEAN` | 47/53 | +0.3900 | 0.0001 | **0.0007** | -0.1593 | 0.1129 | **0.2258** |
| `qwen25_3b_fp4_proper_eos:KV-STRICT-CLEAN` | 77/23 | -0.1017 | 0.2491 | **0.4981** | -0.2643 | 0.0088 | **0.0264** |
| `qwen25_7b_nf4_proper_eos:KV-STRICT-CLEAN` | 63/37 | +0.3030 | 0.0036 | **0.0108** | +0.3091 | 0.0036 | **0.0144** |

### 2.3 Outlier Diagnostic: `qwen25_3b_fp4_proper_eos / JSON-EXT-CLEAN` (Pearson `+0.390` vs Spearman `-0.159`)

- Distribution of `P(boundary_eos)` (`n=100`): `min=0.032598`, `Q1=0.997424`, `median=0.998138`, `Q3=0.999055`, `max=0.999612`.
- Extreme low-probability tail (`P < 0.90`): **16** items (`pass=0, fail=16`).
- Saturated bulk (`P >= 0.90`): **84** items (`pass=47, fail=37`); `P >= 0.99`: **84** items (`pass=47, fail=37`).
- Excluding `P < 0.90` outliers: Pearson `r = -0.6133`, Spearman `ρ = -0.5988`.

## 3. Boundary Probability Saturation Analysis (`fp16`, `proper_eos`)

| Model | Scope | Kind | Mean `P` | Median `P` | `P >= 0.99` | `P >= 0.999` |
|---|---|---|---:|---:|---:|---:|
| `phi35_mini` | `ALL` | `boundary` | 0.9980 | 1.0000 | 92.2% | 75.0% |
| `phi35_mini` | `ALL` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `phi35_mini` | `JSON-EXT-CLEAN` | `boundary` | 0.9921 | 0.9948 | 69.0% | 0.0% |
| `phi35_mini` | `JSON-EXT-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `phi35_mini` | `KV-STRICT-CLEAN` | `boundary` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `phi35_mini` | `KV-STRICT-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `phi35_mini` | `TOOL-CALL-CLEAN` | `boundary` | 0.9999 | 0.9999 | 100.0% | 100.0% |
| `phi35_mini` | `TOOL-CALL-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_3b` | `ALL` | `boundary` | 0.8354 | 0.9998 | 75.0% | 75.0% |
| `qwen25_3b` | `ALL` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_3b` | `JSON-EXT-CLEAN` | `boundary` | 0.9998 | 0.9998 | 100.0% | 100.0% |
| `qwen25_3b` | `JSON-EXT-CLEAN` | `control` | 0.9999 | 1.0000 | 100.0% | 100.0% |
| `qwen25_3b` | `KV-STRICT-CLEAN` | `boundary` | 0.6711 | 0.9866 | 50.0% | 50.0% |
| `qwen25_3b` | `KV-STRICT-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_3b` | `TOOL-CALL-CLEAN` | `boundary` | 0.9997 | 0.9997 | 100.0% | 100.0% |
| `qwen25_3b` | `TOOL-CALL-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `ALL` | `boundary` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `ALL` | `control` | 0.9602 | 1.0000 | 86.7% | 83.3% |
| `qwen25_7b` | `JSON-EXT-CLEAN` | `boundary` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `JSON-EXT-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `KV-STRICT-CLEAN` | `boundary` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `KV-STRICT-CLEAN` | `control` | 0.8807 | 0.9990 | 60.0% | 50.0% |
| `qwen25_7b` | `TOOL-CALL-CLEAN` | `boundary` | 1.0000 | 1.0000 | 100.0% | 100.0% |
| `qwen25_7b` | `TOOL-CALL-CLEAN` | `control` | 1.0000 | 1.0000 | 100.0% | 100.0% |

## 4. FP4 Semantic Error Decomposition (3 Negatively Correlated Cells)

| Cell | `strict_pass` (mean `P_b`) | `wrapper_drift` | `delim_drop` | `semantic_fail` (mean `P_b`) | Subtypes & Field Mismatches |
|---|---:|---:|---:|---:|---|
| `phi35_mini_fp4_proper_eos:JSON-EXT-CLEAN` | 34 (0.9755) | 0 | 0 | 66 (0.9940) | `{'valid_schema_value_mismatch': 64, 'json_parse_or_dup_failure': 1, 'missing_or_extra_keys': 1} / {'date_mismatch': 59, 'amount_mismatch': 18, 'id_mismatch': 5}` |
| `phi35_mini_fp4_proper_eos:KV-STRICT-CLEAN` | 86 (1.0000) | 1 | 1 | 12 (1.0000) | `{'kv_missing_field_or_unparseable': 12} / {}` |
| `qwen25_3b_fp4_proper_eos:KV-STRICT-CLEAN` | 69 (0.9998) | 8 | 0 | 23 (1.0000) | `{'kv_missing_field_or_unparseable': 23} / {}` |

## 5. Stop Token Frequency Audit (Exp A: `phi35_mini`, All 8 Runs × 3 Tasks)

> **Methodological Note**: Raw generated token ID sequences were not stored in the Cycle 03 logs. Accordingly, we do NOT claim direct observation of the next-token transition immediately following <|end|> (32007); we strictly report the observed stop_token_id frequency distribution and the +1.0 token mean generation length difference between legacy_eos and proper_eos.

| Precision | `eos_mode` | Task | `stop_token_id` Counts | `hit_max` | Mean Tok | Median Tok |
|---|---|---|---|---:|---:|---:|
| `fp16` | `legacy_eos` | `JSON-EXT-CLEAN` | `{'None_max_len': 100}` | 100 | 96.0 | 96.0 |
| `fp16` | `legacy_eos` | `KV-STRICT-CLEAN` | `{'32000': 100}` | 0 | 25.9 | 26.0 |
| `fp16` | `legacy_eos` | `TOOL-CALL-CLEAN` | `{'32000': 1, 'None_max_len': 99}` | 99 | 95.3 | 96.0 |
| `fp16` | `proper_eos` | `JSON-EXT-CLEAN` | `{'32007': 100}` | 0 | 44.7 | 45.0 |
| `fp16` | `proper_eos` | `KV-STRICT-CLEAN` | `{'32007': 100}` | 0 | 24.9 | 25.0 |
| `fp16` | `proper_eos` | `TOOL-CALL-CLEAN` | `{'32007': 100}` | 0 | 32.9 | 33.5 |
| `int8` | `legacy_eos` | `JSON-EXT-CLEAN` | `{'32000': 9, 'None_max_len': 91}` | 91 | 91.4 | 96.0 |
| `int8` | `legacy_eos` | `KV-STRICT-CLEAN` | `{'32000': 100}` | 0 | 25.9 | 26.0 |
| `int8` | `legacy_eos` | `TOOL-CALL-CLEAN` | `{'32000': 85, 'None_max_len': 15}` | 15 | 42.9 | 35.5 |
| `int8` | `proper_eos` | `JSON-EXT-CLEAN` | `{'32007': 100}` | 0 | 44.7 | 45.0 |
| `int8` | `proper_eos` | `KV-STRICT-CLEAN` | `{'32007': 100}` | 0 | 24.9 | 25.0 |
| `int8` | `proper_eos` | `TOOL-CALL-CLEAN` | `{'32007': 100}` | 0 | 32.9 | 33.5 |
| `nf4` | `legacy_eos` | `JSON-EXT-CLEAN` | `{'32000': 100}` | 0 | 45.7 | 46.0 |
| `nf4` | `legacy_eos` | `KV-STRICT-CLEAN` | `{'32000': 100}` | 0 | 25.9 | 26.0 |
| `nf4` | `legacy_eos` | `TOOL-CALL-CLEAN` | `{'32000': 100}` | 0 | 33.9 | 34.5 |
| `nf4` | `proper_eos` | `JSON-EXT-CLEAN` | `{'32007': 100}` | 0 | 44.7 | 45.0 |
| `nf4` | `proper_eos` | `KV-STRICT-CLEAN` | `{'32007': 100}` | 0 | 24.9 | 25.0 |
| `nf4` | `proper_eos` | `TOOL-CALL-CLEAN` | `{'32007': 100}` | 0 | 32.9 | 33.5 |
| `fp4` | `legacy_eos` | `JSON-EXT-CLEAN` | `{'32000': 80, 'None_max_len': 20}` | 20 | 55.9 | 47.0 |
| `fp4` | `legacy_eos` | `KV-STRICT-CLEAN` | `{'32000': 87, 'None_max_len': 13}` | 13 | 34.9 | 26.0 |
| `fp4` | `legacy_eos` | `TOOL-CALL-CLEAN` | `{'32000': 98, 'None_max_len': 2}` | 2 | 35.2 | 35.0 |
| `fp4` | `proper_eos` | `JSON-EXT-CLEAN` | `{'32007': 87, 'None_max_len': 13}` | 13 | 51.9 | 46.0 |
| `fp4` | `proper_eos` | `KV-STRICT-CLEAN` | `{'32007': 96, 'None_max_len': 4}` | 4 | 33.0 | 25.0 |
| `fp4` | `proper_eos` | `TOOL-CALL-CLEAN` | `{'32007': 100}` | 0 | 33.0 | 33.5 |
