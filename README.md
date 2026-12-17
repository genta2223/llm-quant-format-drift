# `llm-quant-format-drift` — Controlled Evaluation of Quantization Format Drift

Controlled, inference-only evaluation measuring how post-training quantization (`fp16` vs. `int8` vs. `4-bit NF4`) decouples **semantic task accuracy (`Parsed Accuracy`)** from **strict format compliance (`Strict Compliance`)** across 3 model families (`SmolLM2`, `Qwen2.5`, `Phi-3.5`), 4 open-weight models, and 3 practical structured-output tasks (`JSON-EXT`, `KV-STRICT`, `TOOL-CALL`) under matched GPU conditions.

## Quick Structure
- `src/generate_dataset.py`: Deterministic synthetic dataset generator (`seed=20261218`, 3 tasks x 100 items x 2 shots = 600 prompts).
- `src/scoring.py`: Dual-axis (`strict_ok` vs. `parsed_ok`) scorer with 5-way format violation taxonomy and prefix frequency tracking.
- `tests/test_scoring.py`: Unit tests (`AST assert == 0`).
- `experiments/cycle01_manifest.json` & `predictions/cycle01_predictions.json`: Pre-registered Cycle 01 manifest & predictions (`QFD-P01..P04`).
- `colab/run_cycle01_inference.py`: Unattended overnight Colab GPU runner (12 runs x 600 prompts = 7,200 records, per-run resume, automatic OOM backoff).
- `experiments/evaluate_cycle01.py`: Single-source CPU evaluator (`--dry-run-selftest` supported).
