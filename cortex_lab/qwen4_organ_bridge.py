"""
Lightweight, cross-platform runtime bridge connecting quantized GGUF Qwen4-35B-A3B
(via llama-server --embeddings --pooling last) to 100%-frozen 43K CORTEX geometric organs.

Zero external training dependencies (requires only Python stdlib, numpy, and torch).
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cortex_lab.cortex_graft_o2 import pack_clause_tensors, split_clause_spans
from cortex_lab.gguf_xray import open_gguf_index


class Qwen4GGUFBridge:
    """Interfaces with live quantized Qwen4-35B-A3B GGUF over llama-server + exact GGUF token_embd/output.weight."""

    def __init__(
        self,
        model_shard1: str | Path,
        device: torch.device,
        *,
        llama_server_exe: str = "llama-server",
        port: int = 18780,
        log_dir: str | Path | None = None,
    ):
        self.model_shard1 = Path(model_shard1)
        self.device = device
        self.llama_server_exe = str(llama_server_exe)
        self.port = int(port)
        self.log_dir = Path(log_dir) if log_dir is not None else Path(tempfile.gettempdir())

        t0 = time.time()
        print("[CORTEX] Loading Qwen4-35B-A3B vocab, token_embd.weight & output.weight from GGUF...", flush=True)
        self.idx = open_gguf_index(str(self.model_shard1), load_vocab=True)
        self.vocab = self.idx.vocab_tokens
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        emb_np, _ = self.idx.decode_tensor("token_embd.weight")  # [248320, 2048]
        out_np, _ = self.idx.decode_tensor("output.weight")      # [248320, 2048]
        self.E_np = emb_np.astype(np.float32)
        self.W_out_np = out_np.astype(np.float32)

        # Generic punctuation/newline delimiter IDs (never break on '!=')
        self.delim_ids: set[int] = set()
        for tid, tok in enumerate(self.vocab):
            s = tok.replace("\u0120", " ").replace("\u010a", "\n")
            if "!" in s and "=" in s:
                continue
            if any(ch in s for ch in (".", "\n", "?", ";", "!")) and not any(c.isalnum() for c in s):
                self.delim_ids.add(tid)
        print(f"[CORTEX] Loaded vocab={len(self.vocab)}, delim_ids={len(self.delim_ids)} ({time.time()-t0:.1f}s)", flush=True)

        self.proc = None
        self.log_f = None

    def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_f = open(self.log_dir / f"cortex_organ_srv_{self.port}.log", "w", encoding="utf-8")
        cmd = [
            self.llama_server_exe,
            "-m", str(self.model_shard1),
            "--port", str(self.port),
            "--host", "127.0.0.1",
            "-ngl", "99",
            "-c", "4096",
            "--flash-attn", "on",
            "--embeddings",
            "--pooling", "last",
            "--embd-normalize", "-1",
            "--reasoning-format", "deepseek",
        ]
        self.proc = subprocess.Popen(cmd, stdout=self.log_f, stderr=subprocess.STDOUT)
        for _ in range(90):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(f"llama-server failed to become ready on port {self.port}")

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
            self.proc = None
        if self.log_f is not None:
            self.log_f.close()
            self.log_f = None

    def tokenize(self, text: str) -> list[int]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/tokenize",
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
            f"http://127.0.0.1:{self.port}/embedding",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
        emb = data[0]["embedding"]
        if isinstance(emb[0], list):
            emb = emb[0]
        return np.asarray(emb[:2048], dtype=np.float32)

    def chat_complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        think: bool = False,
    ) -> tuple[str, int]:
        """Run chat completion directly on the SAME dual-mode llama-server process."""
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "messages": msgs,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode("utf-8"))
        msg = d["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        usage = d.get("usage") or {}
        toks = int(usage.get("completion_tokens", 0))
        return text, toks

    def extract_prompt_feature(self, prompt: str) -> dict[str, Any]:
        h_last = self.embed_single(prompt)
        tids = self.tokenize(prompt)
        spans = split_clause_spans(tids, self.delim_ids)
        if not spans:
            spans = [(0, len(tids))]

        h0_raw = torch.tensor(self.E_np[tids], dtype=torch.float32)
        h0_seq = h0_raw / (h0_raw.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
        hm_seq = h0_seq.clone()
        h_last_unit = torch.tensor(h_last / (float(np.sqrt(np.mean(h_last ** 2))) + 1e-6), dtype=torch.float32)

        for s, e in spans:
            seg = h0_seq[s:e]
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
            cmean = torch.cumsum(seg, dim=0) / torch.arange(1, L_seg + 1, dtype=torch.float32).unsqueeze(-1)
            pos_ramp = torch.linspace(-1.0, 1.0, steps=L_seg, dtype=torch.float32).unsqueeze(-1)
            hm_seg = (
                seg
                + 0.65 * torch.roll(prev1, shifts=256, dims=-1)
                + 0.45 * torch.roll(prev2, shifts=512, dims=-1)
                + 0.45 * torch.roll(next1, shifts=768, dims=-1)
                + 0.40 * torch.roll(cmean, shifts=1024, dims=-1)
                + 0.25 * torch.roll(h_last_unit.unsqueeze(0).expand(L_seg, -1), shifts=1280, dims=-1)
            )
            for freq_i in range(16):
                ang = pos_ramp[:, 0] * (freq_i + 1) * math.pi * 0.5
                hm_seg[:, 1536 + 2 * freq_i] += 0.35 * torch.sin(ang)
                hm_seg[:, 1536 + 2 * freq_i + 1] += 0.35 * torch.cos(ang)
            hm_seq[s:e] = hm_seg

        packed = pack_clause_tensors(h0_seq, hm_seq, spans, store_dtype=torch.float16)
        return {
            "c_h0": packed["c_h0"].cpu(),
            "c_hm": packed["c_hm"].cpu(),
            "c_tmask": packed["c_tmask"].cpu(),
            "h_last": torch.tensor(h_last, dtype=torch.float16).cpu(),
            "tids": tids,
            "spans": spans,
        }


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
            scores = h @ Wc.T
            cols.append(torch.logsumexp(scores, dim=-1))
        return torch.stack(cols, dim=-1)
