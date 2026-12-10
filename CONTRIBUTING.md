# Contributing to CORTEX — Artificial Cognition

Thank you for helping turn neural networks from opaque black boxes into verifiable, reproducible glass-box scientific instruments.

## Core Scientific Standards (Non-Negotiable)

Every pull request that adds a benchmark, interpretability metric, training intervention, or cross-model steering method **must** satisfy five rigor rules:

1. **Zero Train / Anchor / Test Overlap:** Assert strict set disjointness in code (`assert not (train_set & test_set)`).
2. **Matched Compute & Parameter Budgets:** When comparing interventions (e.g., Uniform LoRA vs. Targeted LRCP vs. `±α` Weight-Space Attention), match exact token budgets, prompt templates, and parameter budgets (or explicitly report the parameter-reduction ratio).
3. **Null Controls Mandatory:** Every representational or causal claim must be evaluated against matched-norm **Shuffled** and **Random Orthogonal** controls.
4. **Honest `PASS / HOLD / FAIL` Reporting:** Negative or partial findings are first-class scientific artifacts. Never hide a `HOLD`, cherry-pick prompts, or inflate missing telemetry into `100%` confidence.
5. **CPU-Only Verifier Receipt:** Every experiment script must emit a SHA-256 sealed JSON artifact in `data/` and add deterministic assertions to `scripts/verify_cortex_v*.py` and `tests/test_cortex_pipeline.py`.

## Development Quickstart

```bash
# 1. Clone and install the zero-dependency core CLI (CPU verification & observatory)
pip install -e .

# 2. Verify all sealed empirical receipts on CPU (< 2 seconds)
cortex verify
python -m unittest discover -s tests -v

# 3. Optional: install PyTorch/PEFT/Transformers extras to run live experiments
pip install -e ".[forge]"

# 4. Launch the 3D Glass-Box Observatory
cortex serve --hooks
```

## Safety & Dual-Use Review

Before submitting new activation-steering, Dark Memory recovery, or weight-editing primitives, read [ETHICS_AND_DUAL_USE.md](ETHICS_AND_DUAL_USE.md) and confirm your PR preserves all non-claim locks and refuses safety-bypass or alignment-removal recipes.
