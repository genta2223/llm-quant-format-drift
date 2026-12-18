# When Quantization Gains Are Artifacts: Stop-Token Confounds and Boundary-Token Probability Shifts in Structured LLM Generation

[![Raw Log Integrity](https://img.shields.io/badge/Raw%20Logs-35%2F35%20PASS-brightgreen)](#reproducibility--verification)
[![Paper Numbers](https://img.shields.io/badge/Paper%20Numbers-34%2F34%20Verified-brightgreen)](#preprint-manuscript)
[![AST Assert](https://img.shields.io/badge/AST%20Assert-0-blue)](#reproducibility--verification)

An append-only, pre-registered empirical study of post-training quantization (`fp16` vs. `int8` vs. `nf4` vs. `fp4`) on structured LLM generation (`JSON-EXT`, `KV-STRICT`, `TOOL-CALL`), spanning **35 single-GPU runs** (**15,000 free-generation records** and **11,950 matched-prefix teacher-forcing probability probes**).

---

## Core Findings (3 Scoped Pillars)

1. **Stop-Token × Quantization Interaction Artifact (up to 100 pp)**:
   - An apparent `+78.0 pp` strict-compliance *gain* from 4-bit `NF4` quantization on `Phi-3.5-mini` (`TOOL-CALL`, `K=0`, Cycle 01) is causally identified via a $2 \times 4$ factorial experiment (`legacy_eos` vs. `proper_eos` × `fp16/int8/nf4/fp4`) as a stop-token configuration artifact:
     - `JSON-EXT-CLEAN`: **DiD = `+1.0000`** (`[+1.0000, +1.0000]`)
     - `TOOL-CALL-CLEAN`: **DiD = `+0.9900`** (`[+0.9700, +1.0000]`)
   - Once all official chat stop tokens (`<|end|> = 32007`) are passed (`proper_eos`), `fp16`, `int8`, and `nf4` all achieve `1.000` strict compliance with `0%` truncation.
2. **Model- and Saturation-Dependent Boundary-Token Post-Softmax Shifts**:
   - After removing stop-token confounds, matched-prefix teacher-forcing measures **post-softmax target-set probability shifts** $|\Delta P|$ at structural boundaries (post-`}` EOS, KV commas) vs. matched non-boundary content controls.
   - `Qwen2.5-3B` shows large, statistically significant boundary selectivity under both `nf4` (`+0.0679`, paired sign-flip permutation Holm $p=0.0003$) and `fp4` (`+0.1476`, Holm $p=0.0003$), strongly coupled with free-generation `syntax_ok` (`fp16`: $r=+0.9506$, `nf4`: $r=+0.7469$, Holm $p=0.0007$).
   - `Qwen2.5-7B` is `100.0%` saturated ($P \ge 0.999$) at boundary positions in `fp16` and shows the reverse contrast (`-0.0817` in `nf4`, `-0.0391` in `fp4`), confirming that boundary selectivity is model- and saturation-dependent rather than a universal law.
3. **3-Axis Nested Scoring ($\text{Strict} \subset \text{Syntax} \subset \text{Value}$) & Append-Only Auditability**:
   - Separates `delimiter_drop_drift`, `wrapper_or_verbosity_drift`, and `semantic_or_syntax_failure`.
   - Proves that negative logit–compliance correlation in `Phi-3.5-mini` `fp4` `JSON-EXT-CLEAN` ($r=-0.5916$) is driven by **semantic corruption** (`66/66` failures, including `59` date mismatches) rather than boundary collapse.

---

## Multi-Cycle Summary (Append-Only Pre-Registration)

| Cycle | Runs (GPU) | Records / TF Probes | Pre-Registered Verdicts | Key Outcome |
|---|---:|---:|---|---|
| **Cycle 01** | 12 (A100-40GB) | 7,200 / 0 | `QFD-P01=SUP, P02=FAL, P03=FAL, P04=SUP` | Discovered `+78 pp` apparent `NF4` gain on `Phi-3.5-mini` (`TOOL-CALL`, `K=0`) |
| **Cycle 02** | 9 (A100-80GB) | 3,600 / 4,950 | `QFD2-P01=SUP, P02=SUP, P03=FAL, P04=FAL` | Multi-EOS removed gain; audited `JSON-EXT` template identifier conflict (`gold 150/150 PASS`) |
| **Cycle 03** | 14 (A100-80GB) | 4,200 / 7,000 | **`QFD3-P01..P04` ALL SUPPORTED** | Causal $2 \times 4$ DiD (`+1.0000`/`+0.9900`), boundary-vs-control selectivity, free-gen coupling |

---

## Preprint Manuscript

- **Compiled Preprint PDF**: [paper/main.pdf](https://github.com/genta2223/llm-quant-format-drift/blob/main/paper/main.pdf) (9 pages, compiled via Tectonic 0.17.0)
- **GitHub Release (`v1.0-preprint`)**: [v1.0-preprint Release](https://github.com/genta2223/llm-quant-format-drift/releases/tag/v1.0-preprint)
- **LaTeX Source (Overleaf-ready, `pdflatex + bibtex`)**: [`paper/main.tex`](paper/main.tex)
- **Bibliography**: [`paper/references.bib`](paper/references.bib)
- **Automated Number Verification**: [`experiments/verify_paper_numbers.py`](experiments/verify_paper_numbers.py) cross-checks **34/34** quantitative figures in `paper/main.tex` directly against the single-source JSON artifacts in `results/`.

---

## Repository Structure

```text
llm-quant-format-drift/
├── paper/
│   ├── main.tex                              # Overleaf-ready arXiv preprint
│   └── references.bib                        # Verified BibTeX bibliography
├── data/
│   ├── cycle01_prompts.json.gz               # 600 prompts (K=0, 4)
│   ├── cycle02_heldout_prompts.json.gz       # 400 disjoint held-out prompts
│   └── cycle03_clean_prompts.json.gz         # 300 clean held-out prompts (boundary + control TF)
├── predictions/                              # Pre-registered prediction JSONs (locked pre-GPU)
├── src/                                      # Dataset generators & 3-axis scorers (scoring.py, scoring_v2.py)
├── colab/                                    # Pinned-revision Colab GPU inference runners
├── experiments/                              # Evaluators, manifests, CPU polish, paper number verifier
├── results/                                  # Append-only raw .json.gz logs (35 runs) & evaluation reports
└── tests/                                    # Unit test suites (test_scoring.py, test_scoring_v2.py)
```

---

## Reproducibility & Verification (CPU-Only, Zero External Dependencies)

All scoring, pre-publication statistical audits, and manuscript number checks run deterministically on CPU using the Python standard library:

```bash
# 1. Unit tests for v1 and 3-axis v2 scorers
python tests/test_scoring.py
python tests/test_scoring_v2.py

# 2. Re-score Cycle 03 (14 runs: 4,200 free-gen + 7,000 TF probes)
python experiments/evaluate_cycle03.py \
  --out-json results/cycle03_evaluation_results.json \
  --out-md results/cycle03_summary.md

# 3. Run all 5 pre-publication CPU polish audits (35/35 raw log integrity, permutation tests, saturation, FP4 decomposition, stop-token audit)
python experiments/polish_cycle03_for_paper.py

# 4. Mechanically verify all 34 manuscript figures against single-source JSONs
python experiments/verify_paper_numbers.py
```
