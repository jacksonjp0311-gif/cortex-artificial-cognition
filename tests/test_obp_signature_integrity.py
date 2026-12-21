"""Regression tests for OBP signature integrity and canonicalization hardening.

Covers issues #4 (signed payload completeness), #44 (fail-closed verification,
strict canonical JSON). These behaviors were previously silently absent;
the tests fail on the pre-fix code.
"""
import dataclasses
import math
import unittest

from cortex_lab.crucible import canonical_sha256, canonical_sha256_legacy
from cortex_lab.organ_bus_protocol import SignedOrganCartridge

KEYS = {"node_a": "***"}


def _cartridge(**overrides):
    base = dict(
        cartridge_id="c1",
        organ_name="O19",
        slot_name="s1",
        source_node_id="node_a",
        source_species="qwen25_7b",
        target_compatible_species=["qwen25_15b"],
        reported_ood_acc=0.96,
        payload_bytes=b"weights",
        signing_key="***",
    )
    for k, v in overrides.items():
        base[k] = v
    return SignedOrganCartridge.package(**base)


class TestOBPSignatureCompleteness(unittest.TestCase):
    def test_honest_cartridge_verifies(self):
        ok, msg = _cartridge().verify_integrity(trusted_keys=KEYS)
        self.assertTrue(ok, msg)

    def test_score_inflation_after_signing_rejected(self):
        # #4: reported_ood_acc must be inside the signed payload.
        fake = dataclasses.replace(_cartridge(), reported_ood_acc=0.9999)
        ok, msg = fake.verify_integrity(trusted_keys=KEYS)
        self.assertFalse(ok)
        self.assertIn("INVALID_HMAC_SIGNATURE", msg)

    def test_species_claim_swap_rejected(self):
        fake = dataclasses.replace(
            _cartridge(), target_compatible_species=["mamba_130m"]
        )
        ok, msg = fake.verify_integrity(trusted_keys=KEYS)
        self.assertFalse(ok)
        self.assertIn("INVALID_HMAC_SIGNATURE", msg)

    def test_missing_keys_fails_closed(self):
        # #44: trusted_keys=None must NOT mean "skip authentication".
        ok, msg = _cartridge().verify_integrity()
        self.assertFalse(ok)
        self.assertIn("NO_TRUSTED_KEYS", msg)

    def test_untrusted_peer_rejected(self):
        ok, msg = _cartridge().verify_integrity(trusted_keys={"node_b": "***"})
        self.assertFalse(ok)
        self.assertIn("UNTRUSTED_PEER", msg)

    def test_explicit_integrity_only_opt_in(self):
        ok, msg = _cartridge().verify_integrity(verify_signature=False)
        self.assertTrue(ok)
        self.assertIn("NO_SIGNATURE", msg)


class TestCanonicalization(unittest.TestCase):
    def test_nan_rejected(self):
        # #44: non-RFC-8259 tokens must not hash silently.
        with self.assertRaises(ValueError):
            canonical_sha256({"x": math.nan})
        with self.assertRaises(ValueError):
            canonical_sha256({"x": math.inf})

    def test_legacy_form_still_available(self):
        # Published receipts hashed under the legacy form must remain verifiable.
        blob = canonical_sha256_legacy({"a": [1, 2], "b": "c"})
        self.assertEqual(len(blob), 64)
        # Legacy and strict forms agree on finite, ASCII payloads.
        self.assertEqual(
            canonical_sha256_legacy({"a": [1, 2], "b": "c"}),
            canonical_sha256({"a": [1, 2], "b": "c"}),
        )

    def test_deterministic_and_key_order_independent(self):
        self.assertEqual(
            canonical_sha256({"a": 1, "b": {"d": 2, "c": 3}}),
            canonical_sha256({"b": {"c": 3, "d": 2}, "a": 1}),
        )


if __name__ == "__main__":
    unittest.main()
