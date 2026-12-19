"""CPU unit tests for `cortex_lab.symbiote_sleep` (Hash-Chained Sleep Crucible & Span Projection)."""
from __future__ import annotations

import random

from cortex_lab.symbiote_cotrain import HELDOUT_WILD_NAMES, TRAIN_NAMES, UNLABELED_DISTILL_NAMES
from cortex_lab.symbiote_sleep import (
    OOD_VAL_NAMES,
    SleepCrucibleLedger,
    build_ood_val_witness_suite,
    build_unlabeled_tracking_distill_pool,
    extract_surface_word_at_tok,
    gen_rich_obj_count_example,
    project_surface_word_to_target_tok,
)


def test_ood_val_disjoint_and_valid():
    assert set(OOD_VAL_NAMES).isdisjoint(set(TRAIN_NAMES))
    assert set(OOD_VAL_NAMES).isdisjoint(set(HELDOUT_WILD_NAMES))
    assert set(OOD_VAL_NAMES).isdisjoint(set(UNLABELED_DISTILL_NAMES))
    suite = build_ood_val_witness_suite(n=40)
    assert len(suite) == 40
    assert all(r["target"] in ("Yes", "No") for r in suite)


def test_sleep_crucible_promote_and_rollback_chain():
    led = SleepCrucibleLedger(min_delta=0.0, max_kl_bits=1e-6)
    r1 = led.decide_and_record(round_id=1, organ_name="Z2", species="55b", pre_ood_acc=0.50, post_ood_acc=0.85, post_chat_kl_bits=0.0)
    assert r1.promoted is True
    r2 = led.decide_and_record(round_id=2, organ_name="Z2", species="55b", pre_ood_acc=0.85, post_ood_acc=0.80, post_chat_kl_bits=0.0)
    assert r2.promoted is False and "ROLLBACK_OOD_REGRESSION" in r2.reason
    r3 = led.decide_and_record(round_id=3, organ_name="Z2", species="55b", pre_ood_acc=0.85, post_ood_acc=0.90, post_chat_kl_bits=0.01)
    assert r3.promoted is False and "ROLLBACK_KL_VIOLATION" in r3.reason
    assert led.verify_chain() is True


def test_cross_tokenizer_surface_word_projection():
    vocab_a = {0: "At", 1: " the", 2: " start", 3: " Nad", 4: "ia", 5: " holds", 6: " emerald"}
    vocab_b = {10: "At", 11: " the", 12: " start", 13: " Nadia", 14: " holds", 15: " em", 16: "erald"}
    w = extract_surface_word_at_tok(lambda ids: vocab_a[ids[0]], [0, 1, 2, 3, 4, 5, 6], 3)
    assert w == "Nadia"
    idx_b = project_surface_word_to_target_tok(lambda ids: vocab_b[ids[0]], [10, 11, 12, 13, 14, 15, 16], w)
    assert idx_b == 3  # index 3 -> token 13 (" Nadia")
    w2 = extract_surface_word_at_tok(lambda ids: vocab_a[ids[0]], [0, 1, 2, 3, 4, 5, 6], 6)
    idx_b2 = project_surface_word_to_target_tok(lambda ids: vocab_b[ids[0]], [10, 11, 12, 13, 14, 15, 16], w2)
    assert idx_b2 == 5  # index 5 -> "em" + "erald"


def test_unlabeled_tracking_and_objcount_generators():
    pool = build_unlabeled_tracking_distill_pool(n=30)
    assert len(pool) == 30
    assert {r["K"] for r in pool} == {3, 5, 7}
    rng = random.Random(7)
    oc = gen_rich_obj_count_example(rng)
    assert oc["total"] >= 1 and "How many" in oc["prompt"]
