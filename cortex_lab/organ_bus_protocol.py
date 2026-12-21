"""
Open Organ Bus Protocol v1.0 (`cortex_lab.organ_bus_protocol`)
==============================================================
SymbioteAI v3.0 (Paper XII / CORTEX v69.0.0) Proof 13:
  Multi-node modular organ exchange & Byzantine poisoning defense across heterogeneous AI nodes:
    - `SignedOrganCartridge`: self-describing `< 1 MB` portable organ/socket artifact with
      SHA-256 payload digest, manifest hash, and HMAC/SHA-256 peer attestation.
    - `OBPPeerNode`: autonomous node (`Qwen-7B`, `Qwen-1.5B`, `Mamba-130M`, or rogue/poisoned
      Byzantine peer) exposing cartridge discovery and enforcing BOTH:
        * Law 21 (Deficit-Gated Symbiotic Directionality): reject any peer cartridge whose
          verified capability does not strictly exceed the receiver's local performance.
        * Law 22 (Cryptographic Rollback Crucible): reject any cartridge with corrupted SHA,
          OOD degradation, or chat KL > 1e-6 bits, recording an immutable hash-chained receipt!
    - Real local HTTP/JSON server option (`OBPNodeHTTPServer`) + in-process deterministic harness.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class SignedOrganCartridge:
    cartridge_id: str
    organ_name: str
    slot_name: str
    source_node_id: str
    source_species: str
    target_compatible_species: list[str]
    reported_ood_acc: float
    payload_b64: str
    payload_sha256: str
    signature_hex: str
    size_bytes: int

    @classmethod
    def package(
        cls,
        *,
        cartridge_id: str,
        organ_name: str,
        slot_name: str,
        source_node_id: str,
        source_species: str,
        target_compatible_species: list[str],
        reported_ood_acc: float,
        payload_bytes: bytes,
        signing_key: str,
    ) -> "SignedOrganCartridge":
        p_sha = hashlib.sha256(payload_bytes).hexdigest()
        p_b64 = base64.b64encode(payload_bytes).decode("ascii")
        # Sign the FULL payload including reported_ood_acc and
        # target_compatible_species: excluding them (as before) let any
        # keyholder inflate the score peers are graded on unsigned —
        # defeating the advertised Byzantine defense (issue #4).
        meta_to_sign = {
            "cartridge_id": cartridge_id,
            "organ_name": organ_name,
            "slot_name": slot_name,
            "source_node_id": source_node_id,
            "source_species": source_species,
            "target_compatible_species": list(target_compatible_species),
            "reported_ood_acc": round(float(reported_ood_acc), 4),
            "payload_sha256": p_sha,
        }
        sig = hmac.new(signing_key.encode("utf-8"), _canonical_json(meta_to_sign), hashlib.sha256).hexdigest()
        return cls(
            cartridge_id=cartridge_id,
            organ_name=organ_name,
            slot_name=slot_name,
            source_node_id=source_node_id,
            source_species=source_species,
            target_compatible_species=list(target_compatible_species),
            reported_ood_acc=round(float(reported_ood_acc), 4),
            payload_b64=p_b64,
            payload_sha256=p_sha,
            signature_hex=sig,
            size_bytes=len(payload_bytes),
        )

    def verify_integrity(
        self,
        trusted_keys: dict[str, str] | None = None,
        *,
        verify_signature: bool = True,
    ) -> tuple[bool, str]:
        try:
            raw = base64.b64decode(self.payload_b64.encode("ascii"))
        except Exception:
            return False, "CORRUPT_BASE64_PAYLOAD"
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != self.payload_sha256:
            return False, f"SHA256_MISMATCH ({actual_sha[:12]} != {self.payload_sha256[:12]})"
        if not verify_signature:
            # Explicit integrity-only mode; callers must ask for it (issue #44).
            return True, "INTEGRITY_OK_NO_SIGNATURE_CHECK"
        # Fail closed (issue #44): a missing/None trusted_keys map must NOT
        # silently mean "skip authentication".
        if trusted_keys is None:
            return False, "NO_TRUSTED_KEYS (signature verification is mandatory; pass verify_signature=False for integrity-only checks)"
        key = trusted_keys.get(self.source_node_id)
        if key is None:
            return False, f"UNTRUSTED_PEER ({self.source_node_id})"
        meta_to_sign = {
            "cartridge_id": self.cartridge_id,
            "organ_name": self.organ_name,
            "slot_name": self.slot_name,
            "source_node_id": self.source_node_id,
            "source_species": self.source_species,
            "target_compatible_species": list(self.target_compatible_species),
            "reported_ood_acc": self.reported_ood_acc,
            "payload_sha256": self.payload_sha256,
        }
        exp = hmac.new(key.encode("utf-8"), _canonical_json(meta_to_sign), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(exp, self.signature_hex):
            return False, "INVALID_HMAC_SIGNATURE"
        return True, "INTEGRITY_OK"

    def decode_payload(self) -> bytes:
        return base64.b64decode(self.payload_b64.encode("ascii"))


class OBPPeerNode:
    """
    Autonomous peer node in an Open Organ Bus Protocol (OBP v1.0) modular AI network.
    Enforces Law 21 (Directional Deficit Gating) + Law 22 (Local OOD & Chat-KL Crucible) on
    every incoming peer cartridge so rogue/poisoned/weaker nodes can NEVER degrade a local host.
    """

    def __init__(
        self,
        node_id: str,
        species: str,
        signing_key: str,
        *,
        local_scores: dict[str, float] | None = None,
        min_gain_pp: float = 0.5,
        max_chat_kl_bits: float = 1e-6,
    ):
        self.node_id = node_id
        self.species = species
        self.signing_key = signing_key
        self.local_scores: dict[str, float] = dict(local_scores or {})
        self.min_gain_pp = float(min_gain_pp)
        self.max_chat_kl_bits = float(max_chat_kl_bits)
        self.published: dict[str, SignedOrganCartridge] = {}
        self.mounted_cartridges: dict[str, SignedOrganCartridge] = {}
        self.audit_ledger: list[dict[str, Any]] = []
        self._tip_hash: str = "0" * 64

    def publish_cartridge(
        self,
        *,
        cartridge_id: str,
        organ_name: str,
        slot_name: str,
        target_compatible_species: list[str],
        reported_ood_acc: float,
        payload_bytes: bytes,
    ) -> SignedOrganCartridge:
        c = SignedOrganCartridge.package(
            cartridge_id=cartridge_id,
            organ_name=organ_name,
            slot_name=slot_name,
            source_node_id=self.node_id,
            source_species=self.species,
            target_compatible_species=target_compatible_species,
            reported_ood_acc=reported_ood_acc,
            payload_bytes=payload_bytes,
            signing_key=self.signing_key,
        )
        self.published[cartridge_id] = c
        return c

    def _append_ledger(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = dict(record)
        rec["prev_hash"] = self._tip_hash
        rec["entry_hash"] = hashlib.sha256(_canonical_json(rec)).hexdigest()
        self._tip_hash = rec["entry_hash"]
        self.audit_ledger.append(rec)
        return rec

    def verify_ledger_chain(self) -> bool:
        prev = "0" * 64
        for row in self.audit_ledger:
            if row["prev_hash"] != prev:
                return False
            body = {k: v for k, v in row.items() if k != "entry_hash"}
            if hashlib.sha256(_canonical_json(body)).hexdigest() != row["entry_hash"]:
                return False
            prev = row["entry_hash"]
        return True

    def evaluate_and_import(
        self,
        cartridge: SignedOrganCartridge,
        local_evaluator: Callable[[SignedOrganCartridge], tuple[float, float]],
        *,
        trusted_keys: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate a remote peer cartridge locally BEFORE accepting:
          1. Cryptographic SHA-256 + optional HMAC signature verification
          2. Local OOD + Chat-KL evaluation via `local_evaluator(cartridge) -> (cand_ood_acc, cand_kl_bits)`
          3. Law 22 anti-drift KL check (`cand_kl_bits <= max_chat_kl_bits`)
          4. Law 21 deficit-gated strict-gain check (`cand_ood_acc - local_acc >= min_gain_pp`)
        """
        ok_int, int_msg = cartridge.verify_integrity(trusted_keys=trusted_keys)
        pre_acc = float(self.local_scores.get(cartridge.slot_name, 0.0))
        if not ok_int:
            return self._append_ledger({
                "receiver": self.node_id,
                "source": cartridge.source_node_id,
                "cartridge_id": cartridge.cartridge_id,
                "slot": cartridge.slot_name,
                "accepted": False,
                "reason": f"REJECT_BYZANTINE_INTEGRITY: {int_msg}",
                "pre_acc": round(pre_acc, 4),
                "post_acc": round(pre_acc, 4),
                "kl_bits": 0.0,
            })

        cand_acc, cand_kl = local_evaluator(cartridge)
        gain_pp = 100.0 * (cand_acc - pre_acc)
        if cand_kl > self.max_chat_kl_bits:
            return self._append_ledger({
                "receiver": self.node_id,
                "source": cartridge.source_node_id,
                "cartridge_id": cartridge.cartridge_id,
                "slot": cartridge.slot_name,
                "accepted": False,
                "reason": f"REJECT_LAW22_KL_DRIFT ({cand_kl:.6f}b > {self.max_chat_kl_bits:.6f}b)",
                "pre_acc": round(pre_acc, 4),
                "post_acc": round(pre_acc, 4),
                "kl_bits": round(float(cand_kl), 6),
            })

        if gain_pp < self.min_gain_pp:
            return self._append_ledger({
                "receiver": self.node_id,
                "source": cartridge.source_node_id,
                "cartridge_id": cartridge.cartridge_id,
                "slot": cartridge.slot_name,
                "accepted": False,
                "reason": f"REJECT_LAW21_DEFICIT_GATE (Local={100*pre_acc:.1f}% vs Peer={100*cand_acc:.1f}%, {gain_pp:+.2f}pp < +{self.min_gain_pp:.1f}pp)",
                "pre_acc": round(pre_acc, 4),
                "post_acc": round(pre_acc, 4),
                "kl_bits": round(float(cand_kl), 6),
            })

        self.mounted_cartridges[cartridge.slot_name] = cartridge
        self.local_scores[cartridge.slot_name] = float(cand_acc)
        return self._append_ledger({
            "receiver": self.node_id,
            "source": cartridge.source_node_id,
            "cartridge_id": cartridge.cartridge_id,
            "slot": cartridge.slot_name,
            "accepted": True,
            "reason": f"ACCEPTED_PEER_CARTRIDGE ({100*pre_acc:.1f}% -> {100*cand_acc:.1f}%, +{gain_pp:.2f}pp, KL={cand_kl:.6f}b)",
            "pre_acc": round(pre_acc, 4),
            "post_acc": round(float(cand_acc), 4),
            "kl_bits": round(float(cand_kl), 6),
        })


class OBPNodeHTTPServer:
    """Real loopback HTTP/JSON server exposing an OBPPeerNode's published cartridges."""

    def __init__(self, node: OBPPeerNode, host: str = "127.0.0.1", port: int = 0):
        self.node = node
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/obp/v1/manifest":
                    body = json.dumps({
                        "node_id": parent.node.node_id,
                        "species": parent.node.species,
                        "cartridges": [asdict(c) for c in parent.node.published.values()],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.httpd = HTTPServer((host, port), _Handler)
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://{host}:{self.port}/obp/v1/manifest"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> str:
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @staticmethod
    def fetch_peer_cartridges(manifest_url: str) -> list[SignedOrganCartridge]:
        with urllib.request.urlopen(manifest_url, timeout=10) as r:
            doc = json.loads(r.read().decode("utf-8"))
        return [SignedOrganCartridge(**c) for c in doc.get("cartridges", [])]
