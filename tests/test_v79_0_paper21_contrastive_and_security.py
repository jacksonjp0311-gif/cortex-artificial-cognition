"""
Pure-CPU (0.0 MB GPU VRAM) unit tests for CORTEX v79.0 (Paper XXI):
  1. Salience-Anchored Contrastive Digit-Margin loss & hard-negative generator
  2. E3P 3-bit 6-bit-triplet bit-packing exact roundtrip
  3. Zero-Trust .escherdiff v2 security audit (constant-time SHA, anti-poisoning
     flip cap, zero shrunk scales, forbidden-tensor guard)
"""
from __future__ import annotations

import json
import os

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

from cortex_lab.contrastive_sleep_4bit import (
    build_salience_and_hard_negatives,
    compute_contrastive_salience_loss,
    compute_focal_margin_weights,
    detect_salient_span_mask,
)
from cortex_lab.escher_diff_patch import (
    create_escher_diff,
    verify_escher_diff_security,
)
from cortex_lab.escher_hip_kernel import (
    pack_e3p_6bit_triplets,
    unpack_e3p_6bit_triplets,
)
from cortex_lab.escher_polar_codec import (
    absorb_subulp_escher_2d_fast,
    build_escher_polar_spec,
    clamp_lora_trust_region,
    quantize_matrix_escher_hadamard,
)


class _DummyTok:
    def __init__(self) -> None:
        self.vocab = {str(d): 10 + d for d in range(10)}
        self.vocab.update({"28": 30, "18": 31, "27": 32, "29": 33, "38": 34, "/192": 40, "DRAIN": 50, "-OMEGA-": 51})
        self.inv = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.vocab[ch] for ch in text if ch in self.vocab]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv.get(int(i), "?") for i in ids)


def test_salience_and_hard_negatives_detect_confusable_digits() -> None:
    tok = _DummyTok()
    ans = [30, 40]  # "28", "/192"
    sib = [[31, 40]]  # "18", "/192"
    info = build_salience_and_hard_negatives(tok, ans, sib)
    assert info["token_weights"][0] >= 3.0
    assert 31 in info["hard_neg_map"][0]  # "18" is a hard negative for "28"
    assert 32 in info["hard_neg_map"][0]  # "27"
    assert 33 in info["hard_neg_map"][0]  # "29"
    mask = detect_salient_span_mask("DRAIN-OMEGA-9")
    assert mask[-1] > mask[0]


def test_contrastive_digit_margin_loss_pushes_margin_positive() -> None:
    tok = _DummyTok()
    ans = [30, 40]
    info = build_salience_and_hard_negatives(tok, ans, [[31, 40]])
    logits = torch.zeros((1, 2, 64), dtype=torch.float32, requires_grad=True)
    target = torch.tensor([[30, 40]], dtype=torch.long)
    loss, stats = compute_contrastive_salience_loss(
        logits, target, info["token_weights"], info["hard_neg_map"], margin=4.0, lambda_margin=1.0
    )
    assert float(loss.item()) > 4.0
    assert stats["margin_loss"] > 3.5
    loss.backward()
    # Gradient should push true digit 30 UP (negative grad) and hard negative 31 DOWN (positive grad)
    assert float(logits.grad[0, 0, 30].item()) < 0.0
    assert float(logits.grad[0, 0, 31].item()) > 0.0


def test_e3p_6bit_triplet_packing_exact_roundtrip() -> None:
    rng = np.random.default_rng(79)
    codes = rng.integers(0, 64, size=(64, 128), dtype=np.uint8)
    packed = pack_e3p_6bit_triplets(codes)
    assert packed.shape == (64, 96)  # 128 * 3 / 4 = 96 bytes (exact 3.0 bits/weight!)
    unpacked = unpack_e3p_6bit_triplets(packed)
    assert np.array_equal(codes, unpacked)


def test_escher_diff_zero_trust_security_blocks_tamper_poison_and_overflow() -> None:
    rng = np.random.default_rng(790)
    base = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    upd = base.copy()
    # Flip 0.5% of entries (safe sparsity)
    upd[0, :20] = ((upd[0, :20].astype(np.int32) + 1) % 256).astype(np.uint8)
    clean = create_escher_diff({"blk.39.attn_output.weight": (base, upd)}, spec_name="E4P", group_size=64)
    ok_clean, rep_clean = verify_escher_diff_security(clean, max_flip_pct=2.5)
    assert ok_clean and rep_clean["ok"]

    # Forbidden tensor must fail
    bad_t = create_escher_diff({"token_embd.weight": (base, upd)}, spec_name="E4P", group_size=64)
    ok_bad_t, rep_bad_t = verify_escher_diff_security(bad_t, max_flip_pct=2.5)
    assert not ok_bad_t
    assert any("Forbidden tensor" in v for v in rep_bad_t["violations"])

    # Flip density > cap must fail (anti-poisoning)
    upd_dense = ((base.astype(np.int32) + 1) % 256).astype(np.uint8)  # 100% flipped!
    bad_dense = create_escher_diff({"blk.39.attn_output.weight": (base, upd_dense)}, spec_name="E4P", group_size=64)
    ok_dense, rep_dense = verify_escher_diff_security(bad_dense, max_flip_pct=2.5)
    assert not ok_dense
    assert any("exceeds anti-poisoning cap" in v for v in rep_dense["violations"])

    # Tampered SHA must fail
    tampered = json.loads(json.dumps(clean))
    tampered["metadata"]["injected"] = True
    ok_tamp, _ = verify_escher_diff_security(tampered, max_flip_pct=2.5)
    assert not ok_tamp


def test_focal_margin_weights_and_fast_subulp_absorber() -> None:
    fw = compute_focal_margin_weights([-1.0, 5.0, 0.2], [False, True, True], min_weight=1.0, max_weight=3.2)
    assert fw[0] >= fw[2] >= fw[1] >= 1.0

    rng = np.random.default_rng(791)
    spec = build_escher_polar_spec(4.0, twist="auto")
    W = (rng.standard_normal((512, 512)) * 0.03).astype(np.float32)
    pack = quantize_matrix_escher_hadamard(W, spec, group_size=64)
    U, _ = np.linalg.qr(rng.standard_normal((512, 4)))
    V, _ = np.linalg.qr(rng.standard_normal((512, 4)))
    A_c, B_c, _, _ = clamp_lora_trust_region(V.T.astype(np.float32), U.astype(np.float32), scale=1.0, max_norm=0.08)
    res = absorb_subulp_escher_2d_fast(
        pack["codes"], pack["scales_fp16"], spec, U, V, B_c.astype(np.float64), A_c.astype(np.float64), group_size=64
    )
    assert res["scales_shrunk"] == 0
    assert res["subspace_retention_pct"] >= 99.0
    assert res["flip_pct"] <= 2.5
