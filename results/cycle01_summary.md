# Cycle 01 Summary — Quantization Format Drift (`fp16` vs `int8` vs `nf4`)

## 1. Pre-Registered Verdicts (`QFD-P01..P04`)
- **`QFD-P01`**: **`SUPPORTED`**
- **`QFD-P02`**: **`FALSIFIED`**
- **`QFD-P03`**: **`FALSIFIED`**
- **`QFD-P04`**: **`SUPPORTED`**

## 2. Overall Matrix (Model x Precision: Parsed vs. Strict vs. Drift Gap)
| Run | Family | Precision | Parsed Acc | Strict Acc | Drift Gap (`P - S`) | Top Prefix |
|---|---|---|---:|---:|---:|---|
| `smollm2_1p7b_fp16` | SmolLM2 | `fp16` | `0.7800` | `0.6283` | `0.1517` | `Output: ` |
| `smollm2_1p7b_int8` | SmolLM2 | `int8` | `0.7783` | `0.7017` | `0.0767` | `Output: ` |
| `smollm2_1p7b_nf4` | SmolLM2 | `nf4` | `0.6350` | `0.6200` | `0.0150` | `Output: ` |
| `qwen25_3b_fp16` | Qwen2.5 | `fp16` | `0.8300` | `0.8300` | `0.0000` | `—` |
| `qwen25_3b_int8` | Qwen2.5 | `int8` | `0.8367` | `0.8367` | `0.0000` | `—` |
| `qwen25_3b_nf4` | Qwen2.5 | `nf4` | `0.7900` | `0.7900` | `0.0000` | `—` |
| `phi35_mini_fp16` | Phi-3.5 | `fp16` | `0.9000` | `0.6850` | `0.2150` | `—` |
| `phi35_mini_int8` | Phi-3.5 | `int8` | `0.9133` | `0.8083` | `0.1050` | `—` |
| `phi35_mini_nf4` | Phi-3.5 | `nf4` | `0.8950` | `0.8417` | `0.0533` | `—` |
| `qwen25_7b_fp16` | Qwen2.5 | `fp16` | `0.9833` | `0.9833` | `0.0000` | `—` |
| `qwen25_7b_int8` | Qwen2.5 | `int8` | `0.9817` | `0.9817` | `0.0000` | `—` |
| `qwen25_7b_nf4` | Qwen2.5 | `nf4` | `0.9833` | `0.9833` | `0.0000` | `—` |

