"""CPU unit tests for `cortex_lab.symbiote_cotrain` (Anti-Collapse Referee & Zero-Overlap Pools)."""
from __future__ import annotations

import random

from cortex_lab.symbiote_cotrain import (
    HELDOUT_WILD_DOMAINS,
    HELDOUT_WILD_NAMES,
    TRAIN_DOMAINS,
    TRAIN_NAMES,
    UNLABELED_DISTILL_NAMES,
    build_55b_forward_paraphrase_prompt,
    build_heldout_wild_witness_suite,
    build_unlabeled_z2_distill_pool,
    compute_z2_gold_answer,
    generate_z2_trace_specs,
    parse_and_referee_55b_paraphrase,
)


def test_disjoint_pools_zero_leakage():
    assert set(TRAIN_NAMES).isdisjoint(set(HELDOUT_WILD_NAMES))
    assert set(TRAIN_NAMES).isdisjoint(set(UNLABELED_DISTILL_NAMES))
    assert set(HELDOUT_WILD_NAMES).isdisjoint(set(UNLABELED_DISTILL_NAMES))
    assert set(TRAIN_DOMAINS).isdisjoint(set(HELDOUT_WILD_DOMAINS))


def test_z2_group_parity_exact():
    assert compute_z2_gold_answer([1, 3, 0]) == "Yes"
    assert compute_z2_gold_answer([1, 4, 0]) == "No"
    assert compute_z2_gold_answer([2, 4, 0]) == "Yes"
    assert compute_z2_gold_answer([2, 0, 4, 4, 0]) == "No"


def test_anti_collapse_referee_accepts_clean_and_rejects_bad():
    rng = random.Random(42)
    spec = generate_z2_trace_specs(rng, 1, TRAIN_NAMES, TRAIN_DOMAINS, min_chain=3, max_chain=3, include_noise_prob=0.0)[0]
    a, b, c = spec.names
    prompt_55b = build_55b_forward_paraphrase_prompt(spec)
    assert a in prompt_55b and b in prompt_55b and c in prompt_55b

    # Construct valid paraphrase matching spec.clause_roles exactly
    r0, r1, r2, _ = spec.clause_roles
    l0 = f"{a} gave an honest and factual statement." if r0 == 1 else f"{a} fabricated a dishonest report."
    l1 = f"{b} vouched that {a} spoke truthfully." if r1 == 3 else f"{b} accused {a} of lying."
    l2 = f"{c} confirmed that {b} is honest." if r2 == 3 else f"{c} insisted that {b} lied."
    l3 = f"Is {c} telling the truth?"
    good_raw = f"1. {l0}\n2. {l1}\n3. {l2}\n4. {l3}"
    rec, reason = parse_and_referee_55b_paraphrase(good_raw, spec)
    assert rec is not None and reason == "ACCEPTED"
    assert rec["target"] == spec.gold_answer

    # Reject polarity flip!
    bad_l0 = f"{a} fabricated a dishonest report." if r0 == 1 else f"{a} gave an honest and factual statement."
    bad_raw = f"1. {bad_l0}\n2. {l1}\n3. {l2}\n4. {l3}"
    rec_bad, reason_bad = parse_and_referee_55b_paraphrase(bad_raw, spec)
    assert rec_bad is None and "polarity_flip" in reason_bad

    # Reject missing entity!
    bad_ent = f"1. Someone gave an honest statement.\n2. {l1}\n3. {l2}\n4. {l3}"
    rec_ent, reason_ent = parse_and_referee_55b_paraphrase(bad_ent, spec)
    assert rec_ent is None and "missing_entity" in reason_ent

    # Reject answer leakage!
    bad_leak = f"1. {l0}\n2. {l1}\n3. {l2}\n4. Is {c} telling the truth? The answer is yes."
    rec_lk, reason_lk = parse_and_referee_55b_paraphrase(bad_leak, spec)
    assert rec_lk is None


def test_heldout_suite_and_distill_pool_sizes():
    wild = build_heldout_wild_witness_suite(n=60)
    assert len(wild) == 60
    assert all(r["target"] in ("Yes", "No") for r in wild)
    pool = build_unlabeled_z2_distill_pool(n=100)
    assert len(pool) == 100
    assert all("prompt" in r and r["hidden_audit_gold"] in ("Yes", "No") for r in pool)
