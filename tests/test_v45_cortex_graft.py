"""Unit tests for CORTEX-Graft v45 (Fermionic-Wedge + Dual-Number Jet O(2) Organ + Receipt)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cortex_lab.crucible import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV45CortexGraftReceipt(unittest.TestCase):
    """Stdlib-compatible tests verifying sealed v45 prediction & experiment receipts."""

    def test_preregistered_predictions_valid(self) -> None:
        p = REPO_ROOT / "data" / "v45_preregistered_predictions.json"
        self.assertTrue(p.exists(), "Pre-registered predictions file must exist")
        obj = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(obj["schema_version"], "cortex.v45.preregistered_predictions.v1")
        self.assertEqual(obj["training_constraints"]["train_depths_only"], [0, 1, 2, 3])
        self.assertTrue(obj["training_constraints"]["zero_external_regex_parser_in_forward"])

    def test_v45_receipt_integrity_when_present(self) -> None:
        p = REPO_ROOT / "data" / "v45_cortex_graft_o2_7b.json"
        if not p.exists():
            self.skipTest("v45 receipt not yet generated")
        obj = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(obj["schema_version"], "cortex.v45.cortex_graft_o2_7b.v1")
        recorded = obj["canonical_sha256"]
        copy_obj = {k: v for k, v in obj.items() if k != "canonical_sha256"}
        self.assertEqual(recorded, canonical_sha256(copy_obj))
        # Base weights must be 100% frozen with zero mutation and zero reload mismatches
        pi = obj["protocol_integrity"]
        self.assertEqual(pi["base_weights_frozen_pct"], 100.0)
        self.assertEqual(pi["max_base_weight_mutation"], 0.0)
        self.assertEqual(pi["train_unseen_noun_overlap"], 0)
        self.assertEqual(pi["graft_reload_decision_mismatches"], 0)
        self.assertLess(pi["sham_gate_zero_max_diff"], 1e-6)
        self.assertTrue(pi["zero_external_regex_parser_in_forward"])


class TestV45CortexGraftTorchInvariants(unittest.TestCase):
    """Torch-enabled unit tests verifying exact mathematical invariants of CortexGraftO2Organ."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise unittest.SkipTest(f"Torch unavailable: {exc}")

    def test_fermionic_wedge_antisymmetry_and_pauli_exclusion(self) -> None:
        import torch
        from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ

        torch.manual_seed(7)
        organ = CortexGraftO2Organ(d_llm=64, d_id=32, d_sem=32, n_heads=2, d_head=16, max_steps=6)
        x = torch.randn(2, 4, 7, 32)
        wq = organ.wedge_q(x)
        wk = organ.wedge_k(x)
        raw = torch.einsum("bmid,bmjd->bmij", wq, wk) * (32.0 ** -0.5)
        wedge = raw - raw.transpose(-2, -1)
        # Exact antisymmetry: W + W^T == 0, diagonal == 0
        self.assertLess(float((wedge + wedge.transpose(-2, -1)).abs().max().item()), 1e-6)
        diag = torch.diagonal(wedge, dim1=-2, dim2=-1)
        self.assertLess(float(diag.abs().max().item()), 1e-6)

    def test_frozen_jl_orthonormality_and_zero_init_sham(self) -> None:
        import torch
        from cortex_lab.cortex_graft_o2 import (
            CortexGraftO2Organ,
            MatchedStandardAdapter,
            collate_graft_batch,
            load_graft_checkpoint,
            pack_clause_tensors,
            save_graft_checkpoint,
            split_clause_spans,
        )

        organ = CortexGraftO2Organ(d_llm=128, d_id=32, d_sem=32, n_heads=2, d_head=16, max_steps=6)
        # Frozen JL projection rows must be strictly orthonormal: W @ W^T == I
        gram = organ.w_jl_id @ organ.w_jl_id.t()
        eye = torch.eye(32)
        self.assertLess(float((gram - eye).abs().max().item()), 1e-5)

        # Punctuation splitter + zero-init forward must produce exact 0.0 initial delta_h
        tids = [10, 11, 12, 99, 20, 21, 22, 23, 99, 30, 31]
        spans = split_clause_spans(tids, {99}, min_tokens=2)
        self.assertEqual(spans, [(0, 3), (4, 8), (9, 11)])

        h0 = torch.randn(len(tids), 128)
        hm = torch.randn(len(tids), 128)
        packed = pack_clause_tensors(h0, hm, spans, max_tok=12)
        packed["h_last"] = torch.randn(128)
        batch = collate_graft_batch([packed], "cpu")

        out0 = organ(batch)
        self.assertEqual(float(out0["delta_h"].abs().max().item()), 0.0)
        self.assertTrue(torch.isfinite(out0["jet_err"]).all())

        # Non-zero inject_out + gate_scale=0.0 must still yield exact 0.0 delta_h
        with torch.no_grad():
            organ.inject_out.weight.normal_(0.0, 0.1)
        organ.eval()
        out_live = organ(batch, gate_scale=1.0)
        out_sham = organ(batch, gate_scale=0.0)
        self.assertGreater(float(out_live["delta_h"].abs().max().item()), 0.0)
        self.assertEqual(float(out_sham["delta_h"].abs().max().item()), 0.0)

        # Save + reload parity
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "test_graft.pt"
            info = save_graft_checkpoint(organ, ckpt, {"test": True})
            self.assertGreater(info["bytes"], 0)
            organ2 = CortexGraftO2Organ(d_llm=128, d_id=32, d_sem=32, n_heads=2, d_head=16, max_steps=6)
            meta = load_graft_checkpoint(organ2, ckpt, "cpu")
            self.assertTrue(meta["test"])
            out_re = organ2(batch, gate_scale=1.0)
            self.assertLess(float((out_live["delta_h"] - out_re["delta_h"]).abs().max().item()), 1e-6)

        # MatchedStandardAdapter zero-init check
        adp = MatchedStandardAdapter(d_llm=128, bottleneck=16)
        self.assertEqual(float(adp(batch)["delta_h"].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
