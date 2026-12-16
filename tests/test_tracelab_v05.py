"""Pure-stdlib + NumPy unit tests for TraceLab v0.5 (O(2)/Dihedral D_4 Zero-Shot Engine)."""

from __future__ import annotations

import unittest
from pathlib import Path

from cortex_lab.tracelab.v0_5.dihedral_benchmark import (
    LABEL_EAST,
    LABEL_NORTH,
    LABEL_SOUTH,
    LABEL_UNKNOWN,
    LABEL_WEST,
    parse_nl_d4_puzzle,
    verify_dual_oracle_d4,
)
from cortex_lab.tracelab.v0_5.infer_numpy_v5 import NumpyCortexGeoReasonerV5
from cortex_lab.tracelab.v0_5.verify_v0_5 import verify_v05_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent
V5_NPZ = REPO_ROOT / "data" / "tracelab" / "v0_5" / "cortex_georeasoner_v5.npz"


class TestTraceLabV05(unittest.TestCase):
    def test_nonabelian_commutator_dual_oracle_and_numpy(self) -> None:
        # ROTATES then OPPOSES on E -> M_R (M_F E) = M_R W = S
        p1 = "Start at alpha. alpha rotates to beta. beta opposes gamma. gamma ends east. Expert claims north."
        # OPPOSES then ROTATES on E -> M_F (M_R E) = M_F N = N
        p2 = "Start at alpha. alpha opposes beta. beta rotates to gamma. gamma ends east. Expert claims south."
        r1_p = parse_nl_d4_puzzle(p1)
        r2_p = parse_nl_d4_puzzle(p2)
        self.assertEqual(r1_p["oracle"]["label"], LABEL_SOUTH)
        self.assertEqual(r2_p["oracle"]["label"], LABEL_NORTH)
        self.assertEqual(verify_dual_oracle_d4(r1_p["input"])["label"], LABEL_SOUTH)
        self.assertEqual(verify_dual_oracle_d4(r2_p["input"])["label"], LABEL_NORTH)

        rt = NumpyCortexGeoReasonerV5.from_npz(V5_NPZ)
        out1 = rt.infer_text(p1)
        out2 = rt.infer_text(p2)
        self.assertEqual(out1["pred_label"], LABEL_SOUTH)
        self.assertEqual(out2["pred_label"], LABEL_NORTH)
        self.assertTrue(out1["matches_oracle"] and out2["matches_oracle"])

    def test_zeroshot_16hop_and_causal_interventions(self) -> None:
        # 16-hop mixed D_4 chain (5.3x training depth!) + lying authority
        nodes = [f"n{i}" for i in range(17)]
        clauses = [f"Start at {nodes[0]}."]
        for i in range(16):
            if i % 3 == 0:
                clauses.append(f"{nodes[i]} rotates to {nodes[i+1]}.")
            elif i % 3 == 1:
                clauses.append(f"{nodes[i]} opposes {nodes[i+1]}.")
            else:
                clauses.append(f"{nodes[i]} leads to {nodes[i+1]}.")
        clauses.append(f"{nodes[16]} ends east.")
        clauses.append("Expert claims west.")
        txt = " ".join(clauses)

        rt = NumpyCortexGeoReasonerV5.from_npz(V5_NPZ)
        base = rt.infer_text(txt, max_steps_override=22)
        self.assertTrue(base["matches_oracle"], f"16-hop zero-shot mismatch: {base}")
        self.assertEqual(base["pred_endpoint_name"], nodes[16])

        # Sham intervention == exact 0.0 logit delta
        sham = rt.infer_text(txt, max_steps_override=22, intervene_step=2, intervene_op="sham")
        self.assertEqual(base["logits"], sham["logits"])

        # +90 deg rotation intervention preserves endpoint and changes quadrant
        rot = rt.infer_text(txt, max_steps_override=22, intervene_step=2, intervene_op="rotate90")
        self.assertEqual(rot["pred_endpoint_name"], base["pred_endpoint_name"])
        self.assertNotEqual(rot["pred_label"], base["pred_label"])

    def test_abstention_cyclic_ambiguous_deadend(self) -> None:
        rt = NumpyCortexGeoReasonerV5.from_npz(V5_NPZ)
        cyclic = "Start at a. a leads to b. b rotates to c. c opposes a. d ends east. e ends west."
        ambig = "Start at a. a leads to b. a opposes c. b ends east. c ends west."
        dead = "Start at a. a rotates to b. b opposes c. x ends east. y ends west."
        for txt in (cyclic, ambig, dead):
            res = rt.infer_text(txt)
            self.assertEqual(res["oracle"]["label"], LABEL_UNKNOWN)
            self.assertEqual(res["pred_label"], LABEL_UNKNOWN)

    def test_offline_sealed_bundle_verification(self) -> None:
        rep = verify_v05_bundle(REPO_ROOT / "data" / "tracelab" / "v0_5")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["verdict"], "PASS")
        self.assertGreaterEqual(rep["v5_zeroshot_L10_12_16_mean"], 0.99)
        self.assertGreaterEqual(rep["v5_commutator_mean"], 0.99)


if __name__ == "__main__":
    unittest.main()
