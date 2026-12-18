# Cycle 03 Evaluation Summary (`llm-quant-format-drift`)

- **Timestamp (UTC)**: `2026-12-18T00:23:23.423764+00:00`
- **Dataset SHA-256**: `0d5302ebe896f79733cd1f62965c6d6e72226427221e1ba216f779f19628c36c`

## 1. Pre-Registered Prediction Verdicts (`QFD3-P01` .. `QFD3-P04`)

| ID | Category | Verdict | Key Evidence |
|---|---|---|---|
| `QFD3-P01` | Clean Baseline Validity | **SUPPORTED** | min fp16 `JSON-EXT-CLEAN` `value_ok` = `1.0` (`{'phi35_mini': 1.0, 'qwen25_3b': 1.0, 'qwen25_7b': 1.0}`) |
| `QFD3-P02` | Stop-Config x Quant DiD | **SUPPORTED** | passing tasks (`nf4`) = `['JSON-EXT-CLEAN', 'TOOL-CALL-CLEAN']` |
| `QFD3-P03` | Boundary vs Control Logit Shift | **SUPPORTED** | passing models (`nf4`, Holm p<0.05) = `['phi35_mini', 'qwen25_3b']` |
| `QFD3-P04` | Boundary Logit <-> Free-Gen Coupling | **SUPPORTED** | qualifying=7, passing=4 |

## 2. Experiment A (`phi35_mini` 2x4 Stop-Config x Precision DiD on `strict_ok`)

| Precision | Task | `fp16` legacy | `q` legacy | `fp16` proper | `q` proper | DiD | 95% CI |
|---|---|---:|---:|---:|---:|---:|---|
| `int8` | `JSON-EXT-CLEAN` | 0.000 | 0.090 | 1.000 | 1.000 | +0.0900 | [+0.0400, +0.1500] |
| `int8` | `KV-STRICT-CLEAN` | 1.000 | 1.000 | 1.000 | 1.000 | +0.0000 | [+0.0000, +0.0000] |
| `int8` | `TOOL-CALL-CLEAN` | 0.010 | 0.850 | 1.000 | 1.000 | +0.8400 | [+0.7700, +0.9100] |
| `nf4` | `JSON-EXT-CLEAN` | 0.000 | 1.000 | 1.000 | 1.000 | +1.0000 | [+1.0000, +1.0000] |
| `nf4` | `KV-STRICT-CLEAN` | 1.000 | 1.000 | 1.000 | 1.000 | +0.0000 | [+0.0000, +0.0000] |
| `nf4` | `TOOL-CALL-CLEAN` | 0.010 | 1.000 | 1.000 | 1.000 | +0.9900 | [+0.9700, +1.0000] |
| `fp4` | `JSON-EXT-CLEAN` | 0.000 | 0.340 | 1.000 | 0.340 | +1.0000 | [+1.0000, +1.0000] |
| `fp4` | `KV-STRICT-CLEAN` | 1.000 | 0.860 | 1.000 | 0.860 | +0.0000 | [+0.0000, +0.0000] |
| `fp4` | `TOOL-CALL-CLEAN` | 0.010 | 0.980 | 1.000 | 0.980 | +0.9900 | [+0.9700, +1.0000] |

## 3. Experiment B (Boundary vs Non-Boundary Control `|Delta P|`)

| Quant | Model | Boundary `|ΔP|` | Control `|ΔP|` | Diff (B - C) | 95% CI | Holm p |
|---|---|---:|---:|---:|---|---:|
| `nf4` | `phi35_mini` | 0.0023 | 0.0000 | +0.0023 | [+0.0018, +0.0029] | 0.0015 |
| `nf4` | `qwen25_3b` | 0.0681 | 0.0002 | +0.0679 | [+0.0530, +0.0816] | 0.0015 |
| `nf4` | `qwen25_7b` | 0.0000 | 0.0817 | -0.0817 | [-0.1057, -0.0585] | 1.0000 |
| `fp4` | `phi35_mini` | 0.0024 | 0.0001 | +0.0023 | [+0.0016, +0.0031] | 0.0015 |
| `fp4` | `qwen25_3b` | 0.1488 | 0.0012 | +0.1476 | [+0.1223, +0.1728] | 0.0015 |
| `fp4` | `qwen25_7b` | 0.0000 | 0.0391 | -0.0391 | [-0.0582, -0.0235] | 1.0000 |
