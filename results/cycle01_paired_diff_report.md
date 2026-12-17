# Cycle 01 Paired Diff Analysis, Exact McNemar Tests & Verbosity Diagnostics

## 1. Key Exact McNemar Test Results (`fp16 -> int8` and `fp16 -> nf4`, Aggregated by Model x Task)
| Model | Transition | Task | Metric | `n10` (Deg.) | `n01` (Imp.) | Net Delta | Exact McNemar $p$ |
|---|---|---|---|---:|---:|---:|---:|
| `smollm2_1p7b` | `fp16_to_int8` | `KV-STRICT` | `strict` | 4 | 46 | `+0.2100` | `4.462e-10` |
| `smollm2_1p7b` | `fp16_to_nf4` | `JSON-EXT` | `strict` | 21 | 0 | `-0.1050` | `9.537e-07` |
| `smollm2_1p7b` | `fp16_to_nf4` | `JSON-EXT` | `parsed` | 21 | 0 | `-0.1050` | `9.537e-07` |
| `smollm2_1p7b` | `fp16_to_nf4` | `KV-STRICT` | `strict` | 8 | 22 | `+0.0700` | `1.612e-02` |
| `smollm2_1p7b` | `fp16_to_nf4` | `KV-STRICT` | `parsed` | 90 | 22 | `-0.3400` | `5.974e-11` |
| `qwen25_3b` | `fp16_to_nf4` | `JSON-EXT` | `strict` | 1 | 8 | `+0.0350` | `3.906e-02` |
| `qwen25_3b` | `fp16_to_nf4` | `JSON-EXT` | `parsed` | 1 | 8 | `+0.0350` | `3.906e-02` |
| `qwen25_3b` | `fp16_to_nf4` | `KV-STRICT` | `strict` | 49 | 27 | `-0.1100` | `1.544e-02` |
| `qwen25_3b` | `fp16_to_nf4` | `KV-STRICT` | `parsed` | 49 | 27 | `-0.1100` | `1.544e-02` |
| `qwen25_3b` | `fp16_to_nf4` | `TOOL-CALL` | `strict` | 9 | 0 | `-0.0450` | `3.906e-03` |
| `qwen25_3b` | `fp16_to_nf4` | `TOOL-CALL` | `parsed` | 9 | 0 | `-0.0450` | `3.906e-03` |
| `phi35_mini` | `fp16_to_int8` | `TOOL-CALL` | `strict` | 0 | 72 | `+0.3600` | `4.235e-22` |
| `phi35_mini` | `fp16_to_nf4` | `JSON-EXT` | `strict` | 0 | 17 | `+0.0850` | `1.526e-05` |
| `phi35_mini` | `fp16_to_nf4` | `TOOL-CALL` | `strict` | 1 | 78 | `+0.3850` | `2.647e-22` |

## 2. Improved Pairs Diagnostics (`fp16` Strict Fail -> `nf4` Strict Pass)
- **`phi35_mini`**: `95` improved pairs | eliminated fp16 violations: `{'markdown_fence': 8, 'extra_suffix': 21, 'multiline_or_other': 65, 'semantic_or_syntax_error': 1}` | mean chars `227.48 -> 76.49` | mean lines `3.14 -> 1.0` | nf4 truncation suspects in improved: `0`
- **`smollm2_1p7b`**: `24` improved pairs | eliminated fp16 violations: `{'semantic_or_syntax_error': 24}` | mean chars `44.88 -> 44.12` | mean lines `1.0 -> 1.0` | nf4 truncation suspects in improved: `0`

## 3. Semantic/Syntax Degradation Error Patterns (Cat D & Cat E)
- **Cat D (`qwen25_3b / KV-STRICT`, fp16->nf4 degraded)**: `{'partial_or_malformed_kv': 49}`
- **Cat E (`smollm2_1p7b / JSON-EXT`, fp16->nf4 degraded)**: `{'wrong_field:id+amount': 19, 'schema_mismatch(miss=amount,date,status;extra=)': 1, 'wrong_field:id': 1}`
