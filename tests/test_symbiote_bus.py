"""Unit tests for SymbioteAI cross-species symbiotic bus (`cortex_lab.symbiote_bus`)."""
from __future__ import annotations

import unittest

from cortex_lab.ncpu_coprocessor import SandboxedPythonExecCoprocessor
from cortex_lab.symbiote_bus import (
    CrossSpeciesAgreementAuditor,
    ParallelTreeOrgan16Verifier,
    SoftDistributionDistiller,
    SymbioticCoTrainingReferee,
    SymbioticSuperAdditiveArbiter,
)


class TestSymbioteBus(unittest.TestCase):
    def test_cross_species_agreement_and_auroc(self) -> None:
        agree, s_ag = CrossSpeciesAgreementAuditor.audit_pair("Yes", " yes ", 0.99, 0.98)
        self.assertTrue(agree)
        self.assertLess(s_ag, 0.5)

        dis, s_dis = CrossSpeciesAgreementAuditor.audit_pair("(B)", "(D)", 0.95, 0.70)
        self.assertFalse(dis)
        self.assertGreater(s_dis, 0.5)

        # Synthetic error-detection check: errors mostly disagree, correct mostly agree
        scores = [0.05, 0.08, 0.10, 0.12, 0.85, 0.90, 0.88, 0.15]
        ag_flags = [True, True, True, True, False, False, False, True]
        correct = [True, True, True, True, False, False, True, False]
        m = CrossSpeciesAgreementAuditor.compute_error_detection_metrics(scores, ag_flags, correct)
        self.assertGreater(m["disagreement_error_auroc"], 0.80)
        self.assertGreater(m["agree_subset_acc"], m["disagree_subset_acc"])

    def test_super_additive_arbiter_routing_and_escalation(self) -> None:
        arb = SymbioticSuperAdditiveArbiter()
        # Slot 0 stays strictly on AI-A (55.5B quiet semantic)
        d0 = arb.decide_algebraic_turn(0, ai_a_answer="Sarcastic")
        self.assertEqual(d0.executor, "AI_A_QUIET_HOST")
        self.assertEqual(d0.answer, "Sarcastic")

        # Slot 6 agreed between 1.5B and Mamba-130M -> instant verified shared organ answer
        d6 = arb.decide_algebraic_turn(6, ai_a_answer="wrong", ai_b_answer="-42", ai_c_answer="-42")
        self.assertEqual(d6.executor, "SHARED_ORGAN_AGREE")
        self.assertEqual(d6.answer, "-42")
        self.assertTrue(d6.cross_species_agree)

        # Slot 4 disagreed between 1.5B and Mamba-130M -> escalates to AI-A organ answer
        d4 = arb.decide_algebraic_turn(4, ai_a_answer="(A)", ai_b_answer="(B)", ai_c_answer="(C)", ai_a_organ_answer="(D)")
        self.assertEqual(d4.executor, "ESCALATED_DISAGREE_AI_A")
        self.assertEqual(d4.answer, "(D)")
        self.assertFalse(d4.cross_species_agree)

    def test_anti_collapse_referees(self) -> None:
        fwd_rows = [
            {"wild_prompt": "Turn right then walk 4 steps north to reach the beacon.", "required_tokens": ["right", "4"]},
            {"wild_prompt": "Walk around randomly.", "required_tokens": ["right", "4"]},
        ]
        acc, stats = SymbioticCoTrainingReferee.filter_forward_paraphrases(fwd_rows)
        self.assertEqual(len(acc), 1)
        self.assertEqual(stats["rejected_anti_collapse"], 1)

        rev_rows = [
            {"prompt": "p1", "qwen15b_pred": "Yes", "mamba130m_pred": "yes"},
            {"prompt": "p2", "qwen15b_pred": "Yes", "mamba130m_pred": "No"},
        ]
        cons, rstats = SymbioticCoTrainingReferee.filter_reverse_consensus_labels(rev_rows)
        self.assertEqual(len(cons), 1)
        self.assertEqual(cons[0]["consensus_label"], "Yes")
        self.assertEqual(rstats["disagreement_rejected"], 1)

    def test_ocyroe_soft_distill_and_parallel_tree_verifier(self) -> None:
        import numpy as np

        t_logits = np.array([[3.0, 1.0, -1.0], [0.0, 2.5, 0.5]])
        kl_same = SoftDistributionDistiller.soft_kl_loss_numpy(t_logits, t_logits, temperature=2.0)
        kl_diff = SoftDistributionDistiller.soft_kl_loss_numpy(-t_logits, t_logits, temperature=2.0)
        self.assertLess(kl_same, 1e-6)
        self.assertGreater(kl_diff, 1.0)

        org16 = SandboxedPythonExecCoprocessor(timeout_sec=2.0)
        code = "def f(nums):\n    return sum(x for x in nums if x > 0)"
        hit = ParallelTreeOrgan16Verifier.verify_candidate_tree(
            org16, code, ["[-1, -2]", "[1, 2]", "[5, -3, 2]", "[7]"], "7"
        )
        self.assertTrue(hit["solved"])
        self.assertEqual(hit["winning_candidate"], "[5, -3, 2]")
        self.assertEqual(hit["branches_checked"], 3)

        miss = ParallelTreeOrgan16Verifier.verify_candidate_tree(
            org16, code, ["[-1, 0]", "[1, 1]"], "99"
        )
        self.assertFalse(miss["solved"])
        self.assertIn("target output is 99", miss["best_feedback"])


if __name__ == "__main__":
    unittest.main()
