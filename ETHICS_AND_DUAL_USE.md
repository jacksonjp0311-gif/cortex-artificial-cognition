# Epistemic Integrity, Safety & Dual-Use Charter

**CORTEX — Artificial Cognition** is an open-source local research workbench designed to make artificial neural networks inspectable, auditable, and empirically testable on consumer hardware. Because CORTEX includes active mid-layer activation hooks, causal circuit localization, and surgical LoRA/DPO adaptation, we publish this explicit charter governing our scientific claims and dual-use responsibilities.

## 1. Epistemic Boundaries (What CORTEX Does NOT Claim)
- **No Biological Equivalence or Mind Reading:** The integrated 3D anatomical human brain (`atlas.html`, Z-Anatomy / BodyParts3D, CC BY-SA 4.0) is strictly an unmapped educational reference. CORTEX never maps transformer layers to cortical regions and makes zero claims of consciousness, subjective thought, sentience, or medical/neurological inference.
- **Zero Fabricated Telemetry:** Whenever upstream logprobs or probability distributions are unavailable, CORTEX explicitly records `prob_available: false` and `null` metrics (`N/A` in UI)—never synthetic `100%` confidence or `0.0` entropy.
- **Honest `PASS / HOLD / FAIL` Reporting:** Every null result, confound discovery, and partial transfer limit is published alongside positive receipts and checked by our standalone CPU-only verifier (`scripts/verify_cortex_v8.py`).

## 2. Dual-Use Awareness & Responsible Use
- **Active Intervention Tools (`register_forward_hook`, `±α` Weight-Space Composition, Surgical DPO):** The same mechanistic techniques that improve mathematical accuracy, coding reliability, calibration honesty, and forgetting resistance could theoretically be misused on local open-weights models to weaken safety refusals or steer toward harmful outputs.
- **Intended Use:** Auditing model reliability, studying causal circuit structure (ICML 2025 MIB), reducing catastrophic forgetting, verifying factual/coding steps, and advancing open safety & alignment research.
- **Recommended Safeguards for Downstream Users:**
  1. Always pair behavioral updates with an unrelated retention & KL-drift check (`RETENTION_SUITE`) and safety-refusal regression checks before deploying folded weights.
  2. Never deploy unverified steered models in safety-critical domains (medical, legal, financial, or autonomous control) without independent human and domain verification.
  3. Preserve SHA-256 receipts and zero-overlap test splits when reporting experimental results derived from CORTEX.
