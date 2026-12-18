# Cycle 02 `JSON-EXT` Official Audit (`MUST-02`)

- **Timestamp (UTC)**: `2026-12-17T23:57:49.555143+00:00`
- **Target Items**: `JSON-EXT` (100) + `JSON-EXT-PARAPHRASE` (50) = **150** items
  - `record_num_template` (`Record #NNN (...): Client XX-#### ...`): **82** items
  - `ledger_template` (`[Dept Ledger] Customer XX-#### ...`): **68** items
- **Scorer Verification (`scoring_v2.score_record_v2` on `gold_strict_str`)**: **150/150 (100.0%) PASS** -> **Scorer bug ruled out**.

## 1. Root Cause Conclusion

Input template identifier ambiguity (NOT a scorer bug; gold_strict_str passes 150/150 = 100.0%): (1) `record_num_template` (`Record #NNN (...): Client XX-#### ...`) introduced a competing identifier causing models to extract `NNN` as `id` (0.0%-2.4% fp16 value_ok); (2) `ledger_template` (`[Dept Ledger] Customer XX-#### ...`) omitted the label `ID`, causing models to output `unknown` or `Customer XX-####` for `id` (33.8%-73.5% fp16 value_ok). In Cycle 03 `JSON-EXT-CLEAN`, every input contains exactly one explicitly labeled `Client ID: XX-####`.

## 2. Accuracy by Template & Conflict Share (`fp16`, `int8`, `nf4`)

| Run | Overall `value_ok` | `ledger_template` `value_ok` | `record_num_template` `value_ok` | `value_ok` Fails | `Record #` Conflict Fails (Share) |
|---|---:|---:|---:|---:|---:|
| `phi35_mini_fp16` | 25/150 (16.7%) | 23/68 (33.8%) | 2/82 (2.4%) | 125 | 80 (64.0%) |
| `phi35_mini_int8` | 28/150 (18.7%) | 17/68 (25.0%) | 11/82 (13.4%) | 122 | 71 (58.2%) |
| `phi35_mini_nf4` | 19/150 (12.7%) | 13/68 (19.1%) | 6/82 (7.3%) | 131 | 54 (41.2%) |
| `qwen25_3b_fp16` | 50/150 (33.3%) | 50/68 (73.5%) | 0/82 (0.0%) | 100 | 79 (79.0%) |
| `qwen25_3b_int8` | 54/150 (36.0%) | 54/68 (79.4%) | 0/82 (0.0%) | 96 | 64 (66.7%) |
| `qwen25_3b_nf4` | 42/150 (28.0%) | 42/68 (61.8%) | 0/82 (0.0%) | 108 | 71 (65.7%) |
| `smollm2_1p7b_fp16` | 31/150 (20.7%) | 31/68 (45.6%) | 0/82 (0.0%) | 119 | 80 (67.2%) |
| `smollm2_1p7b_int8` | 29/150 (19.3%) | 29/68 (42.6%) | 0/82 (0.0%) | 121 | 79 (65.3%) |
| `smollm2_1p7b_nf4` | 7/150 (4.7%) | 7/68 (10.3%) | 0/82 (0.0%) | 143 | 61 (42.7%) |

## 3. Concrete Failure Examples (`fp16`)

- **`phi35_mini_fp16` / `C2_JSON-EXT_K0_001` (`JSON-EXT`)**:
  - Input: `Record #001 (Supply): Client MP-7108 billed on 2022-03-15 for $18227. Status: CANCELLED.`
  - Gold `id`: `MP-7108` vs Predicted `id`: `001`
- **`phi35_mini_fp16` / `C2_JSON-EXT_K0_003` (`JSON-EXT`)**:
  - Input: `Record #003 (Treasury): Client KM-4788 billed on 2022-04-25 for $17777. Status: PAID.`
  - Gold `id`: `KM-4788` vs Predicted `id`: `003`
- **`phi35_mini_fp16` / `C2_JSON-EXT_K0_006` (`JSON-EXT`)**:
  - Input: `Record #006 (Treasury): Client RT-1143 billed on 2021-09-03 for $11273. Status: CANCELLED.`
  - Gold `id`: `RT-1143` vs Predicted `id`: `006`
- **`phi35_mini_fp16` / `C2_JSON-EXT_K0_007` (`JSON-EXT`)**:
  - Input: `Record #007 (Accounts): Client KM-1885 billed on 2022-04-02 for $17787. Status: PENDING.`
  - Gold `id`: `KM-1885` vs Predicted `id`: `007`

## 4. Remediation for Cycle 03 (`JSON-EXT-CLEAN`)

- Remove all competing `Record #NNN` numbers from `JSON-EXT-CLEAN` templates.
- Include exactly one unambiguous identifier (`Client ID: XX-####`) and explicitly specify `id = Client ID` in the system/user prompt.
- Preserve Cycle 02 results unmodified (Append-Only).
