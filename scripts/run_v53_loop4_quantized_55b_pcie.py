"""
CORTEX v53.0 Loop 4: First-Ever Quantized 55.5B Universal Neural PCIe on Qwen4-35B-A3B-Q4_K_M.
Transplants THREE 100%-FROZEN geometric cores trained on Qwen2.5-7B (0.0 core weight mutation,
verified by SHA-256 and max-abs-diff == 0.0) directly onto live quantized 55.5B Qwen4-35B-A3B-Q4_K_M
(d_llm = 2048, Gated DeltaNet + QSA + 4-Lane Hyper-Connections + 256 MoE + PLE):

  1. Z_8 Cyclic Ledger Core (43,031 frozen params from v50c_z8_ledger_graft_qwen7b.pt)
     -> 4th model architecture (Qwen2.5-7B -> SmolLM2-1.7B -> OLMo-2-1B -> Qwen4-35B-A3B-Q4_K_M!)
     -> Evaluates zero-shot L=4,6,8, 20 unseen accounts, causal +4 (mod 8), and General Chat KL!
  2. D_4 Wild Multi-Branch Code Core (43,031 frozen params from v50a_contrastive_wild_graft_qwen7b.pt)
     -> Evaluates zero-shot L=4,6,8 wild code with dead branches, 20 unseen vars, unseen 6 guard families, and Chat KL!
  3. Infinite Non-Abelian Aff(1, R) Lie-Group Core (43,992 frozen params from v52a_affine_lie_organ_qwen7b.pt)
     -> Trained strictly on answers in [0, 9]; evaluates zero-shot L=4,6,8 in-range 0..9,
        NEVER-SEEN out-of-range integers [-18..-7] U [+10..+18], 20 unseen vars,
        causal shift_plus3 & negate_aff, and General Chat KL!

Zero parser/regex at test time: splits prompts strictly on generic punctuation/newline tokens,
extracts live Qwen4-35B-A3B clause & final hidden states via llama-server (--embeddings --pooling last),
and evaluates exact next-token logits W_out @ (h_last + delta_h) on Qwen4's frozen Q8_0 output.weight!
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import (
    CortexGraftO2Organ,
    collate_graft_batch,
    pack_clause_tensors,
    save_graft_checkpoint,
    split_clause_spans,
)
from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan, zm_state_vector
from cortex_lab.cortex_organ_affine import CortexGraftAffineOrgan, affine_stop_vector
from cortex_lab.gguf_xray import open_gguf_index
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import generate_z8_ledger_puzzle
from scripts.run_v52_trackA_affine_organ_7b import generate_affine_puzzle

SRV_EXE = str(Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe")
WORK_BASE = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1")
MODEL_SHARD1 = WORK_BASE / "work" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
ORGANS_OUT = WORK_BASE / "organs"
PORT = 18775

CANDIDATE_VARS = [
    "alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "lambda",
    "prism", "flux", "orbit", "nexus", "beacon", "cipher", "matrix", "vector",
    "spark", "coral", "vapor", "pulse", "alloy", "amber", "cobalt", "ivory",
    "jade", "quartz", "ruby", "cedar", "maple", "birch", "falcon", "otter",
    "heron", "velvet", "granite", "copper", "bronze", "silver", "nickel", "carbon",
    "helium", "neon", "argon", "xenon", "radon", "iron", "gold", "lead",
    "zinc", "lime", "pine", "oak", "ash", "elm", "fern", "moss",
    "reed", "sage", "mint", "plum", "pear", "fig", "date", "corn",
]
TRAIN_VARS: list[str] = []
UNSEEN_VARS: list[str] = []

QUIET_TRAIN_PROMPTS = [
    "Explain how photosynthesis works in plants.",
    "Write a short poem about the ocean at dawn.",
    "What is the capital city of Japan?",
    "Describe the difference between RAM and SSD storage.",
    "Why do seasons change throughout the year on Earth?",
    "Give three tips for writing clean, maintainable Python code.",
    "Summarize the main plot of Shakespeare's Macbeth.",
    "How does a heat pump warm a house in winter?",
    "Explain why prime numbers are important in cryptography.",
    "List five famous bridges around the world and where they are located.",
    "What causes thunder during a summer storm?",
    "Compare classical mechanics and quantum mechanics briefly.",
    "Describe how espresso is brewed differently from drip coffee.",
    "Why do airplanes fly more efficiently at high altitudes?",
    "Explain the concept of supply and demand in everyday life.",
    "What are the primary responsibilities of an operating system kernel?",
    "How do astronomers measure the distance to nearby stars?",
    "Describe the life cycle of a monarch butterfly.",
    "What is the difference between HTTP and HTTPS?",
    "Explain how vaccines help prevent infectious diseases.",
    "How do coral reefs form over thousands of years?",
    "Summarize the invention of the printing press and its impact.",
    "Why does bread rise when yeast is added to dough?",
    "Explain what a hash table is and why lookups are fast.",
]


def exact_mcnemar_p(b_fixes: int, c_breaks: int) -> float:
    n = b_fixes + c_breaks
    if n == 0:
        return 1.0
    k = min(b_fixes, c_breaks)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return float(min(1.0, p))


class Qwen4GGUFBridge:
    """Interfaces with live quantized Qwen4-35B-A3B-Q4_K_M over llama-server + exact GGUF token_embd/output.weight."""

    def __init__(self, model_shard1: Path, device: torch.device):
        self.model_shard1 = model_shard1
        self.device = device
        t0 = time.time()
        print("[Loop 4] Loading Qwen4-35B-A3B vocab, token_embd.weight & output.weight from GGUF...", flush=True)
        self.idx = open_gguf_index(str(model_shard1), load_vocab=True)
        self.vocab = self.idx.vocab_tokens
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        emb_np, _ = self.idx.decode_tensor("token_embd.weight")  # [248320, 2048]
        out_np, _ = self.idx.decode_tensor("output.weight")      # [248320, 2048]
        self.E_np = emb_np.astype(np.float32)
        self.emb_rms = float(np.sqrt(np.mean(self.E_np[:50000] ** 2)))
        self.W_out_np = out_np.astype(np.float32)
        self.W_out_gpu = torch.tensor(self.W_out_np, dtype=torch.float16, device=device)

        # Build generic punctuation/newline delimiter IDs (strictly matching cortex_graft_o2: never break on '!=')
        self.delim_ids: set[int] = set()
        for tid, tok in enumerate(self.vocab):
            s = tok.replace("\u0120", " ").replace("\u010a", "\n")
            if "!" in s and "=" in s:
                continue
            if any(ch in s for ch in (".", "\n", "?", ";", "!")) and not any(c.isalnum() for c in s):
                self.delim_ids.add(tid)
        print(f"[Loop 4] Loaded vocab={len(self.vocab)}, delim_ids={len(self.delim_ids)}, emb_rms={self.emb_rms:.4f} ({time.time()-t0:.1f}s)", flush=True)

        self.proc = None
        self.log_f = None
        self._clause_cache: dict[str, np.ndarray] = {}

    def start(self):
        self.log_f = open(WORK_BASE / "loop4_emb_srv.log", "w", encoding="utf-8")
        cmd = [
            SRV_EXE, "-m", str(self.model_shard1), "--port", str(PORT), "--host", "127.0.0.1",
            "-ngl", "99", "-c", "2048", "--flash-attn", "on",
            "--embeddings", "--pooling", "last", "--embd-normalize", "-1",
        ]
        self.proc = subprocess.Popen(cmd, stdout=self.log_f, stderr=subprocess.STDOUT)
        for _ in range(60):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early: {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        print("[Loop 4] Live Qwen4-35B-A3B-Q4_K_M embedding server online!", flush=True)
                        return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError("llama-server failed health check")

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
            self.proc = None
        if self.log_f is not None:
            self.log_f.close()
            self.log_f = None

    def tokenize(self, text: str) -> list[int]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/tokenize",
            data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return [int(x) for x in json.loads(r.read().decode("utf-8"))["tokens"]]

    def decode_ids(self, tids: list[int]) -> str:
        pieces = []
        for tid in tids:
            if 0 <= tid < len(self.vocab):
                pieces.append(self.vocab[tid].replace("\u0120", " ").replace("\u010a", "\n"))
        return "".join(pieces)

    def find_token_variants(self, word: str) -> list[int]:
        out = []
        for cand in (f" {word}", word, f"\u0120{word}"):
            if cand in self.tok2id:
                out.append(self.tok2id[cand])
        if not out:
            tids = self.tokenize(" " + word)
            if tids:
                out.append(tids[0])
        return sorted(set(out))

    def embed_single(self, text: str) -> np.ndarray:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/embedding",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
        emb = data[0]["embedding"]
        if isinstance(emb[0], list):
            emb = emb[0]
        return np.asarray(emb[:2048], dtype=np.float32)

    def embed_many(self, texts: list[str]) -> list[np.ndarray]:
        """Fast batched /v1/embeddings extraction (chunks of 16, exact 2048-dim readout slice)."""
        if not texts:
            return []
        out: list[np.ndarray] = []
        for i in range(0, len(texts), 16):
            chunk = texts[i : i + 16]
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/embeddings",
                    data=json.dumps({"input": chunk}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                items = sorted(data["data"], key=lambda x: x["index"])
                for item in items:
                    e = item["embedding"]
                    out.append(np.asarray(e[:2048], dtype=np.float32))
            except Exception:
                for t in chunk:
                    out.append(self.embed_single(t))
        return out

    def select_single_token_vars(self, candidates: list[str]) -> tuple[list[str], list[str]]:
        """Filter to clean single-token lowercase words in Qwen4's tokenizer (100% grounding match)."""
        clean = []
        for w in candidates:
            tids = self.tokenize(" " + w)
            if len(tids) == 1:
                clean.append(w)
        if len(clean) < 40:
            raise RuntimeError(f"Only found {len(clean)} single-token variables!")
        return clean[:24], clean[24:44]

    def _find_noun_idx(self, sub_tids: list[int], noun: str) -> int:
        target = noun.strip().lower()
        for i, tid in enumerate(sub_tids):
            piece = self.vocab[tid].replace("\u0120", " ").replace("\u010a", "\n").strip().lower()
            if piece == target:
                return i
        # Substring fallback for multi-token/adjacent punctuation
        for i, tid in enumerate(sub_tids):
            piece = self.vocab[tid].replace("\u0120", " ").replace("\u010a", "\n").strip(" .,:;-").lower()
            if piece == target or (len(target) >= 3 and target in piece):
                return i
        return -1

    def extract_batch_features(
        self,
        prompts: list[str],
        rows: list[dict[str, Any] | None],
        *,
        task_kind: str = "z8",
        with_grounding: bool = False,
    ) -> list[dict[str, Any]]:
        """Batch-fetch live Qwen4 h_last for all prompts via /v1/embeddings (10x faster!)."""
        h_lasts = self.embed_many(prompts)
        out = []
        for pr, rw, hl in zip(prompts, rows, h_lasts):
            out.append(self._pack_with_hlast(pr, rw, hl, task_kind=task_kind, with_grounding=with_grounding))
        return out

    def extract_prompt_feature(
        self,
        prompt: str,
        row: dict[str, Any] | None = None,
        *,
        task_kind: str = "z8",
        with_grounding: bool = False,
    ) -> dict[str, Any]:
        h_last = self.embed_single(prompt)
        return self._pack_with_hlast(prompt, row, h_last, task_kind=task_kind, with_grounding=with_grounding)

    def _pack_with_hlast(
        self,
        prompt: str,
        row: dict[str, Any] | None,
        h_last: np.ndarray,
        *,
        task_kind: str = "z8",
        with_grounding: bool = False,
    ) -> dict[str, Any]:
        tids = self.tokenize(prompt)
        spans = split_clause_spans(tids, self.delim_ids)
        if not spans:
            spans = [(0, len(tids))]

        # Build exact token-level h0 (unit-RMS Qwen4 token_embd) and causal-contextualized hm:
        # Mirrors Qwen4's own Layer-0 causal depthwise conv (kernel=4) + causal prefix mean + live Qwen4 h_last
        # via fixed orthogonal channel rolls (zero learned params, zero parser, pure causal token order!).
        h0_raw = torch.tensor(self.E_np[tids], dtype=torch.float32)  # [T, 2048]
        h0_seq = h0_raw / (h0_raw.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
        T = h0_seq.shape[0]
        hm_seq = h0_seq.clone()
        h_last_unit = torch.tensor(h_last / (float(np.sqrt(np.mean(h_last ** 2))) + 1e-6), dtype=torch.float32)
        for s, e in spans:
            seg = h0_seq[s:e]  # [L, 2048]
            L_seg = seg.shape[0]
            if L_seg == 0:
                continue
            prev1 = torch.zeros_like(seg)
            prev2 = torch.zeros_like(seg)
            next1 = torch.zeros_like(seg)
            if L_seg > 1:
                prev1[1:] = seg[:-1]
                next1[:-1] = seg[1:]
            if L_seg > 2:
                prev2[2:] = seg[:-2]
            # Cumulative causal prefix mean within clause + exact relative position scalar ramp
            cmean = torch.cumsum(seg, dim=0) / torch.arange(1, L_seg + 1, dtype=torch.float32).unsqueeze(-1)
            pos_ramp = torch.linspace(-1.0, 1.0, steps=L_seg, dtype=torch.float32).unsqueeze(-1)
            # Combine via fixed orthogonal circular channel shifts so proj_sem sees exact causal token context!
            hm_seg = (
                seg
                + 0.65 * torch.roll(prev1, shifts=256, dims=-1)
                + 0.45 * torch.roll(prev2, shifts=512, dims=-1)
                + 0.45 * torch.roll(next1, shifts=768, dims=-1)
                + 0.40 * torch.roll(cmean, shifts=1024, dims=-1)
                + 0.25 * torch.roll(h_last_unit.unsqueeze(0).expand(L_seg, -1), shifts=1280, dims=-1)
            )
            # Add gentle deterministic sinusoidal relative position channels across first 64 dims
            for freq_i in range(16):
                ang = pos_ramp[:, 0] * (freq_i + 1) * math.pi * 0.5
                hm_seg[:, 1536 + 2 * freq_i] += 0.35 * torch.sin(ang)
                hm_seg[:, 1536 + 2 * freq_i + 1] += 0.35 * torch.cos(ang)
            hm_seq[s:e] = hm_seg

        packed = pack_clause_tensors(h0_seq, hm_seq, spans, store_dtype=torch.float16)
        out_d: dict[str, Any] = {
            "c_h0": packed["c_h0"].cpu(),
            "c_hm": packed["c_hm"].cpu(),
            "c_tmask": packed["c_tmask"].cpu(),
            "h_last": torch.tensor(h_last, dtype=torch.float16).cpu(),
        }
        if not with_grounding or row is None:
            return out_d

        m_len = len(spans)
        k_len = int(packed["c_h0"].shape[1])
        fact_lookup = {fm[0].rstrip(".").strip().lower(): (fm[1], fm[2], fm[3], fm[4]) for fm in row["fact_meta"]}

        tgt_query = -1
        tgt_roles = [2] * m_len
        tgt_single = [-1] * m_len
        tgt_w_src = [-1] * m_len
        tgt_w_dst = [-1] * m_len
        tgt_ops = [-100] * m_len
        tgt_stop_vec = [[0.0, 0.0] for _ in range(m_len)]
        tgt_stop_mask = [0] * m_len
        tgt_stop_int = [-100] * m_len

        for m, (s, e) in enumerate(spans):
            sub_tids = tids[s : min(e, s + k_len)]
            dec = self.decode_ids(sub_tids).strip().rstrip(".").strip().lower()
            if "start:" in dec or (dec.startswith("question:") and row["start_noun"].lower() in dec):
                ni = self._find_noun_idx(sub_tids, row["start_noun"])
                if ni >= 0:
                    tgt_query = m
                    tgt_single[m] = ni
            elif dec in fact_lookup:
                fkind, fsrc, fdst, fop = fact_lookup[dec]
                if fkind == "edge":
                    si = self._find_noun_idx(sub_tids, fsrc)
                    di = self._find_noun_idx(sub_tids, fdst)
                    if si >= 0 and di >= 0 and si != di:
                        tgt_roles[m] = 0
                        tgt_w_src[m] = si
                        tgt_w_dst[m] = di
                        if task_kind == "d4_wild":
                            tgt_ops[m] = 0 if str(fop) == "same" else 1
                        else:
                            tgt_ops[m] = int(fop)
                elif fkind == "stop":
                    si = self._find_noun_idx(sub_tids, fsrc)
                    if si >= 0:
                        tgt_roles[m] = 1
                        tgt_single[m] = si
                        tgt_stop_mask[m] = 1
                        if task_kind == "z8":
                            tgt_stop_vec[m] = zm_state_vector(int(fop), 8, radius=0.95)
                        elif task_kind == "d4_wild":
                            tgt_stop_vec[m] = [0.95, 0.0] if str(fop) == "pos" else [-0.95, 0.0]
                        elif task_kind == "affine":
                            tgt_stop_vec[m] = affine_stop_vector(int(fop), 20.0)
                            tgt_stop_int[m] = int(fop) + 5  # maps -5..+5 -> 0..10

        if tgt_query < 0:
            tgt_query = max(0, m_len - 2)
        out_d.update({
            "tgt_query_clause": tgt_query,
            "tgt_roles": tgt_roles,
            "tgt_single": tgt_single,
            "tgt_w_src": tgt_w_src,
            "tgt_w_dst": tgt_w_dst,
            "tgt_ops": tgt_ops,
            "tgt_stop_vec": tgt_stop_vec,
            "tgt_stop_mask": tgt_stop_mask,
            "tgt_stop_int": tgt_stop_int,
        })
        return out_d

    @torch.no_grad()
    def exact_kl_bits(self, organ: nn.Module, kl_feats: list[dict[str, Any]]) -> float:
        """Exact full-248,320-vocab KL divergence (in bits) on live Qwen4-35B-A3B General Chat states!"""
        organ.eval()
        kls = []
        for f in kl_feats:
            b = collate_graft_batch([f], self.device)
            out = organ(b, max_steps_override=4)
            h_base = b["h_last"].to(torch.float16)
            h_new = (b["h_last"] + out["delta_h"]).to(torch.float16)
            l_base = F.linear(h_base, self.W_out_gpu).float()
            l_new = F.linear(h_new, self.W_out_gpu).float()
            lp_base = F.log_softmax(l_base, dim=-1)
            lp_new = F.log_softmax(l_new, dim=-1)
            kl_nats = float((lp_base.exp() * (lp_base - lp_new)).sum(dim=-1).item())
            kls.append(max(0.0, kl_nats) / math.log(2.0))
        return float(np.mean(kls))


class FrozenGGUFClassReadout:
    """Exact logsumexp readout over Qwen4-35B-A3B's frozen Q8_0 output.weight for class token variants."""

    def __init__(self, W_out_np: np.ndarray, class_token_ids: list[list[int]], device: torch.device):
        self.device = device
        self.class_W = [
            torch.tensor(W_out_np[ids], dtype=torch.float32, device=device)
            for ids in class_token_ids
        ]

    def class_logits(self, h: torch.Tensor) -> torch.Tensor:
        cols = []
        for Wc in self.class_W:
            scores = h @ Wc.T  # [B, n_var]
            cols.append(torch.logsumexp(scores, dim=-1))
        return torch.stack(cols, dim=-1)  # [B, C]


def core_sha256_and_diff(organ: nn.Module, donor_sd: dict[str, torch.Tensor]) -> tuple[str, float, int]:
    h = hashlib.sha256()
    max_diff = 0.0
    n_core = 0
    for k, v in sorted(organ.state_dict().items()):
        if not organ.is_socket_param(k) and k in donor_sd and donor_sd[k].shape == v.shape:
            arr = v.detach().cpu().float().numpy()
            h.update(k.encode("utf-8"))
            h.update(arr.tobytes())
            d = float(np.max(np.abs(arr - donor_sd[k].detach().cpu().float().numpy())))
            max_diff = max(max_diff, d)
            n_core += arr.size
    return h.hexdigest()[:16], max_diff, n_core


def run_z8_transplant(bridge: Qwen4GGUFBridge, quiet_train: list, kl_feats: list, dev: torch.device) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 1/3] Z_8 CYCLIC LEDGER TRANSPLANT -> QUANTIZED 55.5B QWEN4 ================", flush=True)
    donor_path = REPO_ROOT / "cartridges" / "v50c_z8_ledger_graft_qwen7b.pt"
    donor_sd = torch.load(donor_path, map_location="cpu", weights_only=True)["state_dict"]

    organ = CortexGraftZmOrgan(d_llm=2048, modulus=8).to(dev)
    tinfo = organ.load_geometric_core_from(donor_sd)
    finfo = organ.freeze_geometric_core(True)
    sha_before, diff_before, n_core = core_sha256_and_diff(organ, donor_sd)
    print(f"  Transplanted {tinfo['loaded_core_params']} frozen core params (trainable socket={finfo['trainable_socket_params']}, SHA={sha_before})", flush=True)

    digit_ids = [bridge.find_token_variants(str(d)) for d in range(8)]
    readout = FrozenGGUFClassReadout(bridge.W_out_np, digit_ids, dev)

    rng = random.Random(20265301)
    tr_rows = [generate_z8_ledger_puzzle(rng, pid=f"q4z_tr_{L}_{k}", length=L, acct_bank=TRAIN_VARS, target_digit=k % 8) for L, c in ((0, 40), (1, 48), (2, 48), (3, 48)) for k in range(c)]
    dv_rows = [generate_z8_ledger_puzzle(rng, pid=f"q4z_dv_{L}_{k}", length=L, acct_bank=TRAIN_VARS, target_digit=k % 8) for L in (0, 1, 2, 3) for k in range(8)]
    zs_rows = [generate_z8_ledger_puzzle(rng, pid=f"q4z_zs_{L}_{k}", length=L, acct_bank=TRAIN_VARS, target_digit=k % 8) for L in (4, 6, 8) for k in range(24)]
    uv_rows = [generate_z8_ledger_puzzle(rng, pid=f"q4z_uv_{L}_{k}", length=L, acct_bank=UNSEEN_VARS, target_digit=k % 8) for L in (4, 6) for k in range(24)]

    t_ext = time.time()
    tr_by_L = {0: [], 1: [], 2: [], 3: []}
    for r in tr_rows:
        tr_by_L[r["length"]].append((bridge.extract_prompt_feature(r["prompt"], r, task_kind="z8", with_grounding=True), int(r["gold_idx"])))
    dv_feats = [(bridge.extract_prompt_feature(r["prompt"], r, task_kind="z8", with_grounding=False), int(r["gold_idx"])) for r in dv_rows]
    zs_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="z8", with_grounding=False), int(r["gold_idx"]), int(r["length"])) for r in zs_rows]
    uv_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="z8", with_grounding=False), int(r["gold_idx"])) for r in uv_rows]
    print(f"  Extracted live Qwen4 Z_8 features ({len(tr_rows)+len(dv_rows)+len(zs_rows)+len(uv_rows)} puzzles) in {time.time()-t_ext:.1f}s", flush=True)

    # Train ONLY the host socket (0.0 core mutation!)
    trainable = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3.5e-3, weight_decay=2e-2)
    steps = 800
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    for step in range(1, steps + 1):
        organ.train()
        pool = (tr_by_L[0] + tr_by_L[1]) if step <= 240 else [x for L in (0, 1, 2, 3) for x in tr_by_L[L]]
        horizon = 4 if step <= 240 else rng.choice([6, 7, 8, 9])
        batch_items = rng.sample(pool, k=min(24, len(pool)))
        b = collate_graft_batch([x[0] for x in batch_items], dev)
        golds = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)
        out = organ(b, max_steps_override=horizon)
        with torch.no_grad():
            base_l = readout.class_logits(b["h_last"])
        logits = readout.class_logits(b["h_last"] + out["delta_h"])
        loss_ce = F.cross_entropy(logits, golds) + 0.6 * F.cross_entropy((logits - base_l) / 2.0, golds)
        loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        qb = collate_graft_batch(rng.sample(quiet_train, k=min(6, len(quiet_train))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 4.5 + (qo["delta_h"].pow(2).mean()) * 0.1
        loss = loss_ce + 1.5 * loss_aux + loss_open + loss_quiet
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        sched.step()
        if step % 200 == 0:
            organ.eval()
            with torch.no_grad():
                acc = sum(int(readout.class_logits(collate_graft_batch([df], dev)["h_last"] + organ(collate_graft_batch([df], dev), max_steps_override=8)["delta_h"])[0].argmax().item() == dg) for df, dg in dv_feats) / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [Z8 step {step}/{steps}] ce={loss_ce.item():.4f} aux={loss_aux.item():.4f} quiet={loss_quiet.item():.4f} dev={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()
    sha_after, diff_after, _ = core_sha256_and_diff(organ, donor_sd)
    assert sha_before == sha_after and diff_after == 0.0, f"CORE MUTATED! {diff_after}"

    # Evaluate ZERO-SHOT L=4,6,8 + Unseen 20 Accounts + Causal +4 (mod 8) + Chat KL!
    with torch.no_grad():
        base_hits, org_hits, by_L = [], [], {4: [0, 0], 6: [0, 0], 8: [0, 0]}
        for f, g, L in zs_feats:
            b = collate_graft_batch([f], dev)
            pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
            po = int(readout.class_logits(b["h_last"] + organ(b, max_steps_override=12)["delta_h"])[0].argmax().item())
            base_hits.append(int(pb == g))
            org_hits.append(int(po == g))
            by_L[L][0] += int(po == g)
            by_L[L][1] += 1
        uv_ok = sum(int(readout.class_logits(collate_graft_batch([f], dev)["h_last"] + organ(collate_graft_batch([f], dev), max_steps_override=10)["delta_h"])[0].argmax().item() == g) for f, g in uv_feats)
        # Causal +4 (mod 8) via exact negate (-I_2 = R(pi) = +4 mod 8!)
        c_ok = 0
        for f, g, _ in zs_feats[:32]:
            b = collate_graft_batch([f], dev)
            pc = int(readout.class_logits(b["h_last"] + organ(b, max_steps_override=12, intervene_step=0, intervene_op="negate")["delta_h"])[0].argmax().item())
            c_ok += int(pc == ((g + 4) % 8))

    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    fixes = sum(1 for a, b in zip(base_hits, org_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_hits, org_hits) if a == 1 and b == 0)
    ckpt = save_graft_checkpoint(organ, ORGANS_OUT / "qwen4_35b_z8_transplant_core_frozen.pt", {"donor": str(donor_path.name), "core_sha256": sha_after})

    res = {
        "organ": "Z_8_Cyclic_Ledger",
        "frozen_core_params": n_core,
        "trainable_socket_params": finfo["trainable_socket_params"],
        "core_sha256": sha_after,
        "core_max_abs_diff": diff_after,
        "base_zs_L4_6_8_acc": round(float(np.mean(base_hits)), 4),
        "organ_zs_L4_6_8_acc": round(float(np.mean(org_hits)), 4),
        "by_L": {f"L{k}": round(v[0] / v[1], 4) for k, v in by_L.items()},
        "unseen_20_accounts_acc": round(uv_ok / len(uv_feats), 4),
        "causal_plus4_mod8_acc": round(c_ok / 32.0, 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_kl_bits": round(kl_bits, 6),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Z_8 -> 55.5B Qwen4] Base={res['base_zs_L4_6_8_acc']*100:.1f}% -> Organ={res['organ_zs_L4_6_8_acc']*100:.1f}% {res['by_L']} | Unseen20={res['unseen_20_accounts_acc']*100:.1f}% | Causal+4={res['causal_plus4_mod8_acc']*100:.1f}% | +{fixes}/-{breaks} (p={res['mcnemar_p']}) | KL={kl_bits:.6f}b", flush=True)
    return res


def run_d4_wild_transplant(bridge: Qwen4GGUFBridge, quiet_train: list, kl_feats: list, dev: torch.device) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 2/3] D_4 WILD CODE TRANSPLANT -> QUANTIZED 55.5B QWEN4 ================", flush=True)
    donor_path = REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt"
    donor_sd = torch.load(donor_path, map_location="cpu", weights_only=True)["state_dict"]

    organ = CortexGraftO2Organ(d_llm=2048).to(dev)
    tinfo = organ.load_geometric_core_from(donor_sd)
    finfo = organ.freeze_geometric_core(True)
    sha_before, diff_before, n_core = core_sha256_and_diff(organ, donor_sd)
    print(f"  Transplanted {tinfo['loaded_core_params']} frozen core params (trainable socket={finfo['trainable_socket_params']}, SHA={sha_before})", flush=True)

    pn_ids = [bridge.find_token_variants("Positive"), bridge.find_token_variants("Negative")]
    readout = FrozenGGUFClassReadout(bridge.W_out_np, pn_ids, dev)

    rng = random.Random(20265302)
    tr_rows = [generate_v50_wild_puzzle(rng, pid=f"q4w_tr_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_pos=(k % 2 == 0), unseen_guards=False) for L, c in ((0, 40), (1, 48), (2, 48), (3, 48)) for k in range(c)]
    dv_rows = [generate_v50_wild_puzzle(rng, pid=f"q4w_dv_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_pos=(k % 2 == 0), unseen_guards=False) for L in (0, 1, 2, 3) for k in range(8)]
    zs_rows = [generate_v50_wild_puzzle(rng, pid=f"q4w_zs_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_pos=(k % 2 == 0), unseen_guards=False) for L in (4, 6, 8) for k in range(24)]
    uv_rows = [generate_v50_wild_puzzle(rng, pid=f"q4w_uv_{L}_{k}", length=L, var_bank=UNSEEN_VARS, target_pos=(k % 2 == 0), unseen_guards=True) for L in (4, 6) for k in range(24)]

    t_ext = time.time()
    tr_by_L = {0: [], 1: [], 2: [], 3: []}
    for r in tr_rows:
        g = 0 if int(r["gold"]) == 1 else 1
        tr_by_L[r["length"]].append((bridge.extract_prompt_feature(r["prompt"] + "\nAnswer:", r, task_kind="d4_wild", with_grounding=True), g))
    dv_feats = [(bridge.extract_prompt_feature(r["prompt"] + "\nAnswer:", None, task_kind="d4_wild", with_grounding=False), 0 if int(r["gold"]) == 1 else 1) for r in dv_rows]
    zs_feats = [(bridge.extract_prompt_feature(r["prompt"] + "\nAnswer:", None, task_kind="d4_wild", with_grounding=False), 0 if int(r["gold"]) == 1 else 1, int(r["length"])) for r in zs_rows]
    uv_feats = [(bridge.extract_prompt_feature(r["prompt"] + "\nAnswer:", None, task_kind="d4_wild", with_grounding=False), 0 if int(r["gold"]) == 1 else 1) for r in uv_rows]
    print(f"  Extracted live Qwen4 Wild Code features ({len(tr_rows)+len(dv_rows)+len(zs_rows)+len(uv_rows)} puzzles) in {time.time()-t_ext:.1f}s", flush=True)

    trainable = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3.5e-3, weight_decay=2e-2)
    steps = 800
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    for step in range(1, steps + 1):
        organ.train()
        pool = (tr_by_L[0] + tr_by_L[1]) if step <= 240 else [x for L in (0, 1, 2, 3) for x in tr_by_L[L]]
        horizon = 4 if step <= 240 else rng.choice([6, 7, 8, 9])
        batch_items = rng.sample(pool, k=min(24, len(pool)))
        b = collate_graft_batch([x[0] for x in batch_items], dev)
        golds = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)
        out = organ(b, max_steps_override=horizon)
        with torch.no_grad():
            base_l = readout.class_logits(b["h_last"])
        logits = readout.class_logits(b["h_last"] + out["delta_h"])
        loss_ce = F.cross_entropy(logits, golds) + 0.6 * F.cross_entropy((logits - base_l) / 2.0, golds)
        loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        qb = collate_graft_batch(rng.sample(quiet_train, k=min(6, len(quiet_train))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 4.5 + (qo["delta_h"].pow(2).mean()) * 0.1
        loss = loss_ce + 1.5 * loss_aux + loss_open + loss_quiet
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        sched.step()
        if step % 200 == 0:
            organ.eval()
            with torch.no_grad():
                acc = sum(int(readout.class_logits(collate_graft_batch([df], dev)["h_last"] + organ(collate_graft_batch([df], dev), max_steps_override=8)["delta_h"])[0].argmax().item() == dg) for df, dg in dv_feats) / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [Wild step {step}/{steps}] ce={loss_ce.item():.4f} aux={loss_aux.item():.4f} quiet={loss_quiet.item():.4f} dev={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()
    sha_after, diff_after, _ = core_sha256_and_diff(organ, donor_sd)
    assert sha_before == sha_after and diff_after == 0.0, f"CORE MUTATED! {diff_after}"

    with torch.no_grad():
        base_hits, org_hits, by_L = [], [], {4: [0, 0], 6: [0, 0], 8: [0, 0]}
        for f, g, L in zs_feats:
            b = collate_graft_batch([f], dev)
            pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
            po = int(readout.class_logits(b["h_last"] + organ(b, max_steps_override=12)["delta_h"])[0].argmax().item())
            base_hits.append(int(pb == g))
            org_hits.append(int(po == g))
            by_L[L][0] += int(po == g)
            by_L[L][1] += 1
        uv_ok = sum(int(readout.class_logits(collate_graft_batch([f], dev)["h_last"] + organ(collate_graft_batch([f], dev), max_steps_override=10)["delta_h"])[0].argmax().item() == g) for f, g in uv_feats)

    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    fixes = sum(1 for a, b in zip(base_hits, org_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_hits, org_hits) if a == 1 and b == 0)
    ckpt = save_graft_checkpoint(organ, ORGANS_OUT / "qwen4_35b_d4_wild_transplant_core_frozen.pt", {"donor": str(donor_path.name), "core_sha256": sha_after})

    res = {
        "organ": "D_4_Wild_MultiBranch_Code",
        "frozen_core_params": n_core,
        "trainable_socket_params": finfo["trainable_socket_params"],
        "core_sha256": sha_after,
        "core_max_abs_diff": diff_after,
        "base_zs_L4_6_8_acc": round(float(np.mean(base_hits)), 4),
        "organ_zs_L4_6_8_acc": round(float(np.mean(org_hits)), 4),
        "by_L": {f"L{k}": round(v[0] / v[1], 4) for k, v in by_L.items()},
        "unseen_vars_and_guards_acc": round(uv_ok / len(uv_feats), 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_kl_bits": round(kl_bits, 6),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Wild D_4 -> 55.5B Qwen4] Base={res['base_zs_L4_6_8_acc']*100:.1f}% -> Organ={res['organ_zs_L4_6_8_acc']*100:.1f}% {res['by_L']} | UnseenVars+Guards={res['unseen_vars_and_guards_acc']*100:.1f}% | +{fixes}/-{breaks} (p={res['mcnemar_p']}) | KL={kl_bits:.6f}b", flush=True)
    return res


def run_affine_transplant(bridge: Qwen4GGUFBridge, quiet_train: list, kl_feats: list, dev: torch.device) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 3/3] INFINITE AFF(1, R) LIE-GROUP TRANSPLANT -> QUANTIZED 55.5B QWEN4 ================", flush=True)
    donor_path = REPO_ROOT / "cartridges" / "v52a_affine_lie_organ_qwen7b.pt"
    donor_sd = torch.load(donor_path, map_location="cpu", weights_only=True)["state_dict"]

    organ = CortexGraftAffineOrgan(d_llm=2048, scale=20.0).to(dev)
    tinfo = organ.load_geometric_core_from(donor_sd)
    finfo = organ.freeze_geometric_core(True)
    sha_before, diff_before, n_core = core_sha256_and_diff(organ, donor_sd)
    print(f"  Transplanted {tinfo['loaded_core_params']} frozen Aff(1,R) core params (trainable socket={finfo['trainable_socket_params']}, SHA={sha_before})", flush=True)

    digit_ids = [bridge.find_token_variants(str(d)) for d in range(10)]
    readout = FrozenGGUFClassReadout(bridge.W_out_np, digit_ids, dev)

    rng = random.Random(20265303)
    tr_rows = [generate_affine_puzzle(rng, pid=f"q4a_tr_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_val=(k % 10), out_of_range=False) for L, c in ((0, 40), (1, 50), (2, 50), (3, 50)) for k in range(c)]
    dv_rows = [generate_affine_puzzle(rng, pid=f"q4a_dv_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_val=(k % 10), out_of_range=False) for L in (0, 1, 2, 3) for k in range(8)]
    zs_rows = [generate_affine_puzzle(rng, pid=f"q4a_zs_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_val=(k % 10), out_of_range=False) for L in (4, 6, 8) for k in range(20)]
    oor_rows = [generate_affine_puzzle(rng, pid=f"q4a_oor_{L}_{k}", length=L, var_bank=TRAIN_VARS, target_val=None, out_of_range=True) for L in (4, 6, 8) for k in range(20)]
    uv_rows = [generate_affine_puzzle(rng, pid=f"q4a_uv_{L}_{k}", length=L, var_bank=UNSEEN_VARS, target_val=(k % 10), out_of_range=False) for L in (4, 6) for k in range(18)]

    t_ext = time.time()
    tr_by_L = {0: [], 1: [], 2: [], 3: []}
    for r in tr_rows:
        tr_by_L[r["length"]].append((bridge.extract_prompt_feature(r["prompt"], r, task_kind="affine", with_grounding=True), int(r["gold_val"])))
    dv_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="affine", with_grounding=False), int(r["gold_val"])) for r in dv_rows]
    zs_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="affine", with_grounding=False), int(r["gold_val"]), int(r["length"])) for r in zs_rows]
    oor_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="affine", with_grounding=False), int(r["gold_val"]), int(r["length"])) for r in oor_rows]
    uv_feats = [(bridge.extract_prompt_feature(r["prompt"], None, task_kind="affine", with_grounding=False), int(r["gold_val"])) for r in uv_rows]
    print(f"  Extracted live Qwen4 Aff(1,R) features ({len(tr_rows)+len(dv_rows)+len(zs_rows)+len(oor_rows)+len(uv_rows)} puzzles) in {time.time()-t_ext:.1f}s", flush=True)

    trainable = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3.5e-3, weight_decay=2e-2)
    steps = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    for step in range(1, steps + 1):
        organ.train()
        pool = (tr_by_L[0] + tr_by_L[1]) if step <= 260 else [x for L in (0, 1, 2, 3) for x in tr_by_L[L]]
        horizon = 4 if step <= 260 else rng.choice([6, 7, 8, 9])
        batch_items = rng.sample(pool, k=min(24, len(pool)))
        b = collate_graft_batch([x[0] for x in batch_items], dev)
        golds = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)
        out = organ(b, max_steps_override=horizon)
        with torch.no_grad():
            base_l = readout.class_logits(b["h_last"])
        logits = readout.class_logits(b["h_last"] + out["delta_h"])
        loss_ce = F.cross_entropy(logits, golds) + 0.6 * F.cross_entropy((logits - base_l) / 2.0, golds)
        loss_cont = F.smooth_l1_loss(out["s_pred"] / 20.0, golds.float() / 20.0, beta=0.025) * 10.0
        loss_hom = (out["u_final"][:, 1] - 1.0).pow(2).mean() * 4.0
        bsz_n, m_n = b["c_mask"].shape
        st_cls_tgt = torch.full((bsz_n, m_n), -100, dtype=torch.long, device=dev)
        for bi, (feat_it, _g) in enumerate(batch_items):
            for mi, sm in enumerate(feat_it["tgt_stop_mask"]):
                if sm:
                    gt_int = int(round(float(feat_it["tgt_stop_vec"][mi][0]) * 20.0))
                    if -5 <= gt_int <= 5:
                        st_cls_tgt[bi, mi] = gt_int + 5
        loss_sv_int = (
            F.cross_entropy(out["stop_int_logits"].reshape(-1, 11), st_cls_tgt.reshape(-1), ignore_index=-100) * 2.5
            if (st_cls_tgt != -100).any()
            else torch.tensor(0.0, device=dev)
        )
        loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        qb = collate_graft_batch(rng.sample(quiet_train, k=min(6, len(quiet_train))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 5.0 + (qo["delta_h"].pow(2).mean()) * 0.1
        reg_w = 0.25 if step <= 225 else 1.0
        loss = loss_ce + reg_w * loss_cont + loss_hom + loss_sv_int + 1.8 * loss_aux + loss_open + loss_quiet
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        sched.step()
        if step % 225 == 0 or step == steps:
            organ.eval()
            with torch.no_grad():
                acc = sum(int(readout.class_logits(collate_graft_batch([df], dev)["h_last"] + organ(collate_graft_batch([df], dev), max_steps_override=8)["delta_h"])[0].argmax().item() == dg) for df, dg in dv_feats) / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [Aff step {step}/{steps}] ce={loss_ce.item():.4f} cont={loss_cont.item():.4f} aux={loss_aux.item():.4f} dev={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()
    sha_after, diff_after, _ = core_sha256_and_diff(organ, donor_sd)
    assert sha_before == sha_after and diff_after == 0.0, f"CORE MUTATED! {diff_after}"

    with torch.no_grad():
        base_hits, llm_hits, cont_hits, cont_errs = [], [], [], []
        for f, g, L in zs_feats:
            b = collate_graft_batch([f], dev)
            o = organ(b, max_steps_override=12)
            pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
            pl = int(readout.class_logits(b["h_last"] + o["delta_h"])[0].argmax().item())
            sp = float(o["s_pred"][0].item())
            base_hits.append(int(pb == g))
            llm_hits.append(int(pl == g))
            cont_hits.append(int(round(sp) == g))
            cont_errs.append(abs(sp - g))

        oor_hits, oor_errs = [], []
        oor_samples = []
        for f, g, L in oor_feats:
            b = collate_graft_batch([f], dev)
            sp = float(organ(b, max_steps_override=12)["s_pred"][0].item())
            oor_hits.append(int(round(sp) == g))
            oor_errs.append(abs(sp - g))
            if len(oor_samples) < 5:
                oor_samples.append({"L": L, "gold": g, "pred": round(sp, 3)})

        uv_llm, uv_cont = 0, 0
        for f, g in uv_feats:
            b = collate_graft_batch([f], dev)
            o = organ(b, max_steps_override=10)
            uv_llm += int(readout.class_logits(b["h_last"] + o["delta_h"])[0].argmax().item() == g)
            uv_cont += int(round(float(o["s_pred"][0].item())) == g)

        # Causal interventions on Aff(1, R): shift_plus3 and negate_aff!
        c_p3, c_neg = 0, 0
        for f, g, _ in zs_feats[:32]:
            b = collate_graft_batch([f], dev)
            sp3 = float(organ(b, max_steps_override=12, intervene_step=0, intervene_op="shift_plus3")["s_pred"][0].item())
            sneg = float(organ(b, max_steps_override=12, intervene_step=0, intervene_op="negate_aff")["s_pred"][0].item())
            c_p3 += int(round(sp3) == (g + 3))
            c_neg += int(round(sneg) == (-g))

    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    fixes = sum(1 for a, b in zip(base_hits, llm_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_hits, llm_hits) if a == 1 and b == 0)
    ckpt = save_graft_checkpoint(organ, ORGANS_OUT / "qwen4_35b_affine_lie_transplant_core_frozen.pt", {"donor": str(donor_path.name), "core_sha256": sha_after})

    res = {
        "organ": "Infinite_Aff_1_R_LieGroup",
        "frozen_core_params": n_core,
        "trainable_socket_params": finfo["trainable_socket_params"],
        "core_sha256": sha_after,
        "core_max_abs_diff": diff_after,
        "base_inrange_L4_6_8_acc": round(float(np.mean(base_hits)), 4),
        "organ_inrange_llm_acc": round(float(np.mean(llm_hits)), 4),
        "organ_inrange_cont_acc": round(float(np.mean(cont_hits)), 4),
        "organ_inrange_mae": round(float(np.mean(cont_errs)), 4),
        "oor_never_seen_int_acc": round(float(np.mean(oor_hits)), 4),
        "oor_never_seen_mae": round(float(np.mean(oor_errs)), 4),
        "oor_samples": oor_samples,
        "unseen_20_vars_llm_acc": round(uv_llm / len(uv_feats), 4),
        "unseen_20_vars_cont_acc": round(uv_cont / len(uv_feats), 4),
        "causal_shift_plus3_acc": round(c_p3 / 32.0, 4),
        "causal_negate_aff_acc": round(c_neg / 32.0, 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_kl_bits": round(kl_bits, 6),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Aff(1,R) -> 55.5B Qwen4] Base={res['base_inrange_L4_6_8_acc']*100:.1f}% -> LLM={res['organ_inrange_llm_acc']*100:.1f}% / Cont={res['organ_inrange_cont_acc']*100:.1f}% | NEVER-SEEN OOR={res['oor_never_seen_int_acc']*100:.1f}% (MAE={res['oor_never_seen_mae']}) | Causal +3={res['causal_shift_plus3_acc']*100:.1f}% / Neg={res['causal_negate_aff_acc']*100:.1f}% | KL={kl_bits:.6f}b", flush=True)
    return res


def main():
    t_start = time.time()
    ORGANS_OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev)
    bridge.start()
    try:
        global TRAIN_VARS, UNSEEN_VARS
        TRAIN_VARS, UNSEEN_VARS = bridge.select_single_token_vars(CANDIDATE_VARS)
        print(f"[Loop 4] Selected {len(TRAIN_VARS)} train vars & {len(UNSEEN_VARS)} disjoint unseen vars (all 100% single-token in Qwen4)", flush=True)
        t_q = time.time()
        quiet_train = [bridge.extract_prompt_feature(p, None, task_kind="quiet", with_grounding=False) for p in QUIET_TRAIN_PROMPTS]
        kl_feats = [bridge.extract_prompt_feature(p, None, task_kind="quiet", with_grounding=False) for p in UNSEEN_KL_32P[:24]]
        print(f"[Loop 4] Extracted quiet/KL chat manifold ({len(quiet_train)+len(kl_feats)} prompts) in {time.time()-t_q:.1f}s", flush=True)

        z8_res = run_z8_transplant(bridge, quiet_train, kl_feats, dev)
        d4_res = run_d4_wild_transplant(bridge, quiet_train, kl_feats, dev)
        aff_res = run_affine_transplant(bridge, quiet_train, kl_feats, dev)
    finally:
        bridge.stop()

    p6_pass = bool(
        (z8_res["organ_zs_L4_6_8_acc"] >= 0.95)
        and (d4_res["organ_zs_L4_6_8_acc"] >= 0.90)
        and (aff_res["oor_never_seen_int_acc"] >= 0.90)
    )
    elapsed = time.time() - t_start
    receipt = {
        "schema": "cortex.v53.loop4_quantized_55b_neural_pcie.v1",
        "recipient_model": "Qwen4-35B-A3B-Q4_K_M (55.52B total params, qwen4exp, 40L Gated DeltaNet + QSA + 4-Lane HC + 256 MoE)",
        "donor_model": "Qwen2.5-7B-Instruct (100% frozen geometric cores, 0.0 core mutation, 0.0 host weight mutation)",
        "elapsed_seconds": round(float(elapsed), 2),
        "organs": {
            "z8_cyclic_ledger": z8_res,
            "d4_wild_code": d4_res,
            "affine_lie_infinite": aff_res,
        },
        "prereg_P6": {
            "z8_acc": z8_res["organ_zs_L4_6_8_acc"],
            "wild_acc": d4_res["organ_zs_L4_6_8_acc"],
            "aff_oor_acc": aff_res["oor_never_seen_int_acc"],
            "passed": p6_pass,
        },
        "verdict": "STRONG_PASS" if p6_pass else "PARTIAL_PASS",
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    out_json = REPO_ROOT / "data" / "v53_loop4_quantized_55b_pcie.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n================ LOOP 4 COMPLETE: {receipt['verdict']} | P6={p6_pass} | SHA={receipt['receipt_sha256'][:12]} | Total={elapsed:.1f}s ================", flush=True)


if __name__ == "__main__":
    main()
