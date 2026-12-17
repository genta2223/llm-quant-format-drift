# Cycle 01 Append-Only 3-Axis Re-Evaluation (`scoring_v2.py`)

- **Append-Only**: Original Cycle 01 verdicts (`QFD-P02/P03 = FALSIFIED`) remain untouched.
- **Axes**: `value_acc` (exact field values, rejecting conflicts/duplicate keys) >= `syntax_acc` (canonical comma/JSON syntax) >= `strict_acc` (zero wrappers/loops).
- **Multiple Testing**: Holm-Bonferroni adjusted across 24 tests per `(shot, axis)` family; paired bootstrap 95% CI (`B=2000`, `seed=20261218`).

## Primary Table — `K=0` (Independent 100-item Prompt Sets per Task)
| Model | Transition | Task | `value` Delta [95% CI] ($p_{\mathrm{Holm}}$) | `syntax` Delta [95% CI] ($p_{\mathrm{Holm}}$) | `strict` Delta [95% CI] ($p_{\mathrm{Holm}}$) |
|---|---|---|---|---|---|
| `smollm2_1p7b` | `fp16_to_int8` | `KV-STRICT` | `-0.09` `[-0.15, -0.04]` (`8.20e-02`) | `-0.09` `[-0.15, -0.04]` (`8.59e-02`) | `+0.36` `[+0.26, +0.46]` (`6.24e-09`) |
| `smollm2_1p7b` | `fp16_to_nf4` | `JSON-EXT` | `-0.21` `[-0.30, -0.14]` (`2.10e-05`) | `-0.21` `[-0.29, -0.14]` (`2.19e-05`) | `-0.21` `[-0.30, -0.13]` (`2.00e-05`) |
| `smollm2_1p7b` | `fp16_to_nf4` | `KV-STRICT` | `-0.90` `[-0.96, -0.84]` (`3.88e-26`) | `-0.90` `[-0.95, -0.84]` (`3.88e-26`) | `-0.08` `[-0.14, -0.03]` (`1.41e-01`) |
| `qwen25_3b` | `fp16_to_nf4` | `KV-STRICT` | `-0.38` `[-0.47, -0.29]` (`1.67e-10`) | `-0.22` `[-0.38, -0.05]` (`3.09e-01`) | `-0.22` `[-0.39, -0.07]` (`2.62e-01`) |
| `qwen25_3b` | `fp16_to_nf4` | `TOOL-CALL` | `-0.09` `[-0.15, -0.04]` (`8.20e-02`) | `-0.09` `[-0.15, -0.04]` (`8.59e-02`) | `-0.09` `[-0.15, -0.04]` (`7.42e-02`) |
| `phi35_mini` | `fp16_to_int8` | `TOOL-CALL` | `+0.01` `[+0.00, +0.03]` (`1.00e+00`) | `+0.01` `[+0.00, +0.03]` (`1.00e+00`) | `+0.70` `[+0.60, +0.79]` (`3.90e-20`) |
| `phi35_mini` | `fp16_to_nf4` | `JSON-EXT` | `-0.01` `[-0.06, +0.04]` (`1.00e+00`) | `-0.01` `[-0.06, +0.04]` (`1.00e+00`) | `+0.16` `[+0.09, +0.24]` (`6.10e-04`) |
| `phi35_mini` | `fp16_to_nf4` | `TOOL-CALL` | `-0.01` `[-0.03, +0.00]` (`1.00e+00`) | `-0.01` `[-0.03, +0.00]` (`1.00e+00`) | `+0.78` `[+0.70, +0.86]` (`1.59e-22`) |

## Primary Table — `K=4` (Independent 100-item Prompt Sets per Task)
| Model | Transition | Task | `value` Delta [95% CI] ($p_{\mathrm{Holm}}$) | `syntax` Delta [95% CI] ($p_{\mathrm{Holm}}$) | `strict` Delta [95% CI] ($p_{\mathrm{Holm}}$) |
|---|---|---|---|---|---|
| `smollm2_1p7b` | `fp16_to_nf4` | `KV-STRICT` | `+0.22` `[+0.14, +0.30]` (`1.14e-05`) | `+0.22` `[+0.14, +0.30]` (`1.14e-05`) | `+0.22` `[+0.15, +0.30]` (`1.14e-05`) |

## Cat D 3-Axis Resolution (`qwen25_3b / KV-STRICT / K=0`)
- **`fp16`**: `value_acc=1.0000`, `syntax_acc=0.6300`, `strict_acc=0.6300`, `delimiter_drop_rate=0.3700`
- **`nf4`**: `value_acc=0.6200`, `syntax_acc=0.4100`, `strict_acc=0.4100`, `delimiter_drop_rate=0.2100`
