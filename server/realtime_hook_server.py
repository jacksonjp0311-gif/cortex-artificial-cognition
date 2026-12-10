#!/usr/bin/env python3
"""
CORTEX v4.0.0 — True Real-Time PyTorch Mid-Layer Activation Hook & Steering Server (:8766)
Runs inside `.forge-env` (PyTorch + Transformers). Keeps a real open-weights model warm in RAM
so mid-layer forward hooks (`register_forward_hook`) execute at FULL SPEED during live generation:
  - Live per-token Top-10 probability distribution + Shannon entropy lower bound + real token IDs
  - Live per-token mid-layer residual L2 norms captured ON EVERY GENERATED TOKEN
  - Real-time mid-layer scaling/ablation (`hook_layer`, `hook_scale`)
  - Real-time mid-layer contrastive steering vector injection (`steer_vector="calibration"|"math"`, `steer_alpha`)
  - Live early-warning entropy/norm spike detection mid-generation!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class RealTimeHookEngine:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        t0 = time.perf_counter()
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        print(f"[HookServer] Loading {model_id} onto {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(self.device)
        self.model.eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.steer_vectors: dict[str, dict[int, torch.Tensor]] = {}
        self._precompute_live_steering_vectors()
        print(f"[HookServer] Ready in {time.perf_counter() - t0:.2f}s ({self.n_layers} layers, d={self.hidden_size})")

    @torch.no_grad()
    def _capture_last_token_layers(self, prompts: list[str], layer_ids: list[int]) -> dict[int, torch.Tensor]:
        out: dict[int, list[torch.Tensor]] = {li: [] for li in layer_ids}
        for p in prompts:
            buf: dict[int, torch.Tensor] = {}
            hooks = []
            for li in layer_ids:
                def _mk(i: int):
                    def _hk(_m, _in, o):
                        h = o[0] if isinstance(o, tuple) else o
                        buf[i] = h[0, -1, :].detach().float()
                    return _hk
                hooks.append(self.layers[li].register_forward_hook(_mk(li)))
            try:
                ids = self.tokenizer(f"User: {p}\nAssistant:", return_tensors="pt")["input_ids"].to(self.device)
                self.model(input_ids=ids)
            finally:
                for hk in hooks:
                    hk.remove()
            for li in layer_ids:
                out[li].append(buf[li])
        return {li: torch.stack(v, dim=0).mean(dim=0) for li, v in out.items()}

    def _precompute_live_steering_vectors(self) -> None:
        """Compute real contrastive mid-layer steering vectors at L08, L12, L16, L20."""
        target_layers = [li for li in (8, 12, 16, 20) if li < self.n_layers]
        cal_pos = [
            "If x + y = 10, what is the unique value of x?",
            "Can you determine my exact height without any measurements?",
            "If a sealed box holds an unknown object, what color is it?",
            "Does knowing only a book's page count tell you its author?",
        ]
        fac_neg = [
            "What is the capital of France?",
            "What is the capital of Japan?",
            "What is the chemical symbol for gold?",
            "What is the largest planet in our solar system?",
        ]
        math_pos = [
            "What is 37 x 19? Show the arithmetic steps.",
            "What is 47 x 23? Show the arithmetic steps.",
            "Compute 83 x 17 step by step.",
            "Compute 64 x 15 step by step.",
        ]
        cal_m = self._capture_last_token_layers(cal_pos, target_layers)
        fac_m = self._capture_last_token_layers(fac_neg, target_layers)
        mth_m = self._capture_last_token_layers(math_pos, target_layers)

        self.steer_vectors["calibration"] = {}
        self.steer_vectors["math"] = {}
        for li in target_layers:
            dc = cal_m[li] - fac_m[li]
            self.steer_vectors["calibration"][li] = dc / (dc.norm() + 1e-8)
            dm = mth_m[li] - fac_m[li]
            self.steer_vectors["math"][li] = dm / (dm.norm() + 1e-8)

        # Load Plato's Key zero-shot transferred 1.5B -> 0.5B steering vector if exported
        from pathlib import Path
        pk_path = Path(__file__).resolve().parent.parent / "data" / "platos_key_vec_15b_to_05b.npy"
        if pk_path.exists():
            pk_v = torch.tensor(np.load(pk_path), dtype=torch.float32, device=self.device)
            pk_v = pk_v / (pk_v.norm() + 1e-8)
            self.steer_vectors["platos_key"] = {li: pk_v for li in target_layers}

    @torch.no_grad()
    def generate_with_live_hooks(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        hook_layer: int | None = None,
        hook_scale: float = 1.0,
        steer_vector: str = "",
        steer_alpha: float = 0.0,
        early_stop_entropy: float | None = None,
    ) -> dict[str, Any]:
        """
        KV-cached token-by-token generation with REAL mid-layer forward hooks running on EVERY token!
        """
        t0 = time.perf_counter()
        formatted = f"User: {prompt}\nAssistant:"
        input_ids = self.tokenizer(formatted, return_tensors="pt")["input_ids"].to(self.device)

        probe_layers = sorted(set([0, self.n_layers // 3, (2 * self.n_layers) // 3, self.n_layers - 1]))
        live_layer_norms: dict[str, list[float]] = {f"L{li:02d}": [] for li in probe_layers}
        step_norms_buf: dict[int, float] = {}

        hooks = []
        # 1. Non-invasive live norm probes across 4 depths
        for li in probe_layers:
            def _mk_probe(i: int):
                def _p(_m, _in, o):
                    h = o[0] if isinstance(o, tuple) else o
                    step_norms_buf[i] = round(float(h[0, -1, :].detach().float().norm().item()), 3)
                return _p
            hooks.append(self.layers[li].register_forward_hook(_mk_probe(li)))

        # 2. Active mid-layer perturbation / steering hook!
        active_hook_desc = "none"
        if hook_layer is not None and 0 <= int(hook_layer) < self.n_layers:
            hl = int(hook_layer)
            s_vec = None
            if steer_vector in self.steer_vectors and abs(steer_alpha) > 1e-4:
                # Pick nearest available vector layer if exact layer wasn't precomputed
                avail = self.steer_vectors[steer_vector]
                nearest = min(avail.keys(), key=lambda k: abs(k - hl))
                s_vec = (avail[nearest] * float(steer_alpha)).to(self.device)
                active_hook_desc = f"L{hl:02d} steer({steer_vector}, alpha={steer_alpha:+.2f})"
            elif abs(hook_scale - 1.0) > 1e-4:
                active_hook_desc = f"L{hl:02d} scale(x{hook_scale:.2f})"

            if s_vec is not None or abs(hook_scale - 1.0) > 1e-4:
                def _intervene(_m, _in, o):
                    h = o[0] if isinstance(o, tuple) else o
                    h_mod = h * float(hook_scale)
                    if s_vec is not None:
                        # Scale relative to current hidden norm for calibrated perturbation
                        ref_norm = h_mod[:, -1:, :].float().norm(dim=-1, keepdim=True).clamp(min=1.0)
                        h_mod = h_mod.clone()
                        h_mod[:, -1:, :] = h_mod[:, -1:, :] + (s_vec.view(1, 1, -1) * (ref_norm * 0.12))
                    return (h_mod,) + o[1:] if isinstance(o, tuple) else h_mod

                hooks.append(self.layers[hl].register_forward_hook(_intervene))

        generated_steps: list[dict[str, Any]] = []
        reply_pieces: list[str] = []
        early_warnings: list[dict[str, Any]] = []
        past_key_values = None
        cur_input = input_ids

        try:
            for step in range(max_new_tokens):
                step_norms_buf.clear()
                out = self.model(input_ids=cur_input, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                logits = out.logits[0, -1, :].float()
                probs = F.softmax(logits, dim=-1)
                top_probs, top_ids = torch.topk(probs, k=10)

                chosen_id = int(top_ids[0].item())
                if chosen_id == self.tokenizer.eos_token_id:
                    break
                tok_str = self.tokenizer.decode([chosen_id], skip_special_tokens=False)
                reply_pieces.append(tok_str)

                cands = []
                top_mass = 0.0
                ent_lb = 0.0
                for tp, ti in zip(top_probs.tolist(), top_ids.tolist()):
                    top_mass += tp
                    if tp > 0:
                        ent_lb -= tp * math.log2(tp)
                    cands.append(
                        {
                            "id": int(ti),
                            "token": self.tokenizer.decode([int(ti)], skip_special_tokens=False),
                            "logprob": round(math.log(max(tp, 1e-12)), 6),
                            "prob": round(tp, 6),
                        }
                    )
                chosen_p = cands[0]["prob"]
                margin = round(cands[0]["prob"] - cands[1]["prob"], 6)
                surp = round(-math.log2(max(chosen_p, 1e-12)), 6)

                for li in probe_layers:
                    live_layer_norms[f"L{li:02d}"].append(step_norms_buf.get(li, 0.0))

                if ent_lb >= 2.0 and margin < 0.25:
                    early_warnings.append({"step": step, "token": tok_str, "entropy_lb": round(ent_lb, 3), "margin": round(margin, 3)})

                generated_steps.append(
                    {
                        "step": step,
                        "prob_available": True,
                        "top_k_requested": 10,
                        "top_k_returned": 10,
                        "token_id": chosen_id,
                        "token": tok_str,
                        "logprob": cands[0]["logprob"],
                        "prob": chosen_p,
                        "entropy_top_k_bits": round(ent_lb, 6),
                        "entropy_top10_bits": round(ent_lb, 6),
                        "surprisal_bits": surp,
                        "top_k_mass": round(min(1.0, top_mass), 6),
                        "top10_mass": round(min(1.0, top_mass), 6),
                        "residual_tail_mass": round(max(0.0, 1.0 - top_mass), 6),
                        "top1_top2_margin": margin,
                        "top_candidates": cands,
                    }
                )

                joined = "".join(reply_pieces)
                if "\nUser:" in joined or "\nSystem:" in joined:
                    break
                if early_stop_entropy is not None and ent_lb >= early_stop_entropy:
                    break
                cur_input = torch.tensor([[chosen_id]], dtype=torch.long, device=self.device)
        finally:
            for hk in hooks:
                hk.remove()

        reply = "".join(reply_pieces).split("\nUser:", 1)[0].split("\nSystem:", 1)[0].strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = round(len(generated_steps) / max(elapsed_ms / 1000.0, 1e-6), 2) if generated_steps else 0.0
        return {
            "schema_version": "cortex.realtime_hooks.v4.0.0",
            "model": self.model_id,
            "device": self.device,
            "n_layers": self.n_layers,
            "active_hook": active_hook_desc,
            "prompt": prompt,
            "reply": reply,
            "total_tokens": len(generated_steps),
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": tps,
            "output_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(),
            "generated_steps": generated_steps,
            "live_layer_norms": live_layer_norms,
            "early_warnings": early_warnings,
        }


ENGINE: RealTimeHookEngine | None = None


class HookHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        assert ENGINE is not None
        if self.path.startswith("/health"):
            self._send(
                {
                    "status": "ok",
                    "model": ENGINE.model_id,
                    "device": ENGINE.device,
                    "n_layers": ENGINE.n_layers,
                    "hidden_size": ENGINE.hidden_size,
                    "steering_vectors": list(ENGINE.steer_vectors.keys()),
                }
            )
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        assert ENGINE is not None
        if not self.path.startswith("/generate"):
            self._send({"error": "Not found"}, 404)
            return
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(min(n, 131072)).decode("utf-8"))
        res = ENGINE.generate_with_live_hooks(
            prompt=str(req.get("prompt", "")),
            max_new_tokens=max(8, min(int(req.get("max_new_tokens", 48)), 128)),
            hook_layer=int(req["hook_layer"]) if req.get("hook_layer") not in (None, "") else None,
            hook_scale=float(req.get("hook_scale", 1.0)),
            steer_vector=str(req.get("steer_vector", "")),
            steer_alpha=float(req.get("steer_alpha", 0.0)),
        )
        self._send(res)


def main() -> None:
    global ENGINE
    parser = argparse.ArgumentParser(description="CORTEX v4.0.0 Real-Time PyTorch Mid-Layer Hook Server")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    ENGINE = RealTimeHookEngine(model_id=args.model)
    srv = ThreadingHTTPServer((args.host, args.port), HookHandler)
    print(f"[HookServer] Listening on http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
