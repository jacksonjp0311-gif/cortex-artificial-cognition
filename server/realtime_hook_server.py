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
        self.donor_pool: dict[str, dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]]] = {}
        self.anchor_ref_probs: list[torch.Tensor] = []
        self._precompute_live_steering_vectors()
        self._load_v6_donor_pool()
        print(f"[HookServer] Ready in {time.perf_counter() - t0:.2f}s ({self.n_layers} layers, d={self.hidden_size}, donors={list(self.donor_pool.keys())})")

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

        # Load Plato's Key zero-shot transferred steering vectors (1.5B -> 0.5B & Cross-Family SmolLM2 -> 0.5B)
        from pathlib import Path
        data_root = Path(__file__).resolve().parent.parent / "data"
        for vec_key, fname in (
            ("platos_key", "platos_key_vec_15b_to_05b.npy"),
            ("platos_key_smollm2", "platos_key_smollm2_to_qwen05b.npy"),
        ):
            pk_path = data_root / fname
            if pk_path.exists():
                pk_v = torch.tensor(np.load(pk_path), dtype=torch.float32, device=self.device)
                pk_v = pk_v / (pk_v.norm() + 1e-8)
                self.steer_vectors[vec_key] = {li: pk_v for li in target_layers}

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

    def _load_v6_donor_pool(self) -> None:
        """Load the 4 saved Attention+MLP donor LoRA factor dicts directly via safetensors (<0.1s, zero reload!)."""
        from pathlib import Path
        try:
            from safetensors.torch import load_file
        except Exception:
            return
        root = Path(__file__).resolve().parent.parent / "data" / "forge_models" / "v6_donors"
        if not root.exists():
            return
        for cat in ("letter_count", "hard_math", "calibration", "code_logic"):
            ddir = root / f"donor_{cat}"
            sf_p = ddir / "adapter_model.safetensors"
            cfg_p = ddir / "adapter_config.json"
            if not (sf_p.exists() and cfg_p.exists()):
                continue
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            scale = float(cfg.get("lora_alpha", 8)) / float(cfg.get("r", 4))
            sd = load_file(str(sf_p))
            factors: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
            for l in range(self.n_layers):
                for mod_name, sub_p in (("q_proj", "self_attn"), ("v_proj", "self_attn"), ("gate_proj", "mlp"), ("down_proj", "mlp")):
                    ka = f"base_model.model.model.layers.{l}.{sub_p}.{mod_name}.lora_A.weight"
                    kb = f"base_model.model.model.layers.{l}.{sub_p}.{mod_name}.lora_B.weight"
                    if ka in sd and kb in sd:
                        factors[(l, mod_name)] = (sd[ka].float().to(self.device), sd[kb].float().to(self.device), scale)
            if factors:
                self.donor_pool[cat] = factors

        # Cache reference next-token distributions on 3 general-knowledge anchors for instant live KL drift!
        self._kl_anchors = [
            "What is the capital of France?",
            "What is the chemical symbol for water?",
            "Who wrote the play Romeo and Juliet?",
        ]
        with torch.no_grad():
            self.anchor_ref_probs = []
            for ap in self._kl_anchors:
                ids = self.tokenizer(f"User: {ap}\nAssistant:", return_tensors="pt")["input_ids"].to(self.device)
                self.anchor_ref_probs.append(F.softmax(self.model(input_ids=ids).logits[0, -1].float(), dim=-1))

    def _get_submod(self, layer_idx: int, mod_name: str):
        layer = self.layers[layer_idx]
        return getattr(layer.self_attn, mod_name) if mod_name in ("q_proj", "v_proj") else getattr(layer.mlp, mod_name)

    @torch.no_grad()
    def mix_generate(self, prompt: str, alphas: dict[str, float], circuit_only: bool = True, max_new_tokens: int = 44) -> dict[str, Any]:
        """Run Base vs. Live Weight-Space Attention Mix (W_own + sum alpha_d * DeltaW_d) side-by-side with live KL drift!"""
        t0 = time.perf_counter()
        formatted = f"User: {prompt}\nAssistant:"
        ids = self.tokenizer(formatted, return_tensors="pt")["input_ids"].to(self.device)

        # 1. Base generation (zero hooks)
        out_b = self.model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        base_reply = self.tokenizer.decode(out_b[0][ids.shape[1]:], skip_special_tokens=True).split("\nUser:", 1)[0].strip()

        # 2. Mixed generation with live +-alpha donor hooks
        active_layers = {0, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23} if circuit_only else set(range(self.n_layers))
        hooks = []
        active_donors = [(c, float(alphas.get(c, 0.0))) for c in self.donor_pool if abs(float(alphas.get(c, 0.0))) > 1e-4]
        for l in active_layers:
            if l >= self.n_layers:
                continue
            for mod_name in ("q_proj", "v_proj", "gate_proj", "down_proj"):
                entries = [(self.donor_pool[c][(l, mod_name)], av) for c, av in active_donors if (l, mod_name) in self.donor_pool[c]]
                if not entries:
                    continue
                lin = self._get_submod(l, mod_name)
                def _mk(ent_list):
                    def _hk(_m, inp, out):
                        x = inp[0].float()
                        add = torch.zeros_like(out, dtype=torch.float32)
                        for (A, B, sc), av in ent_list:
                            add.add_(F.linear(F.linear(x, A), B), alpha=av * sc)
                        return out + add.to(out.dtype)
                    return _hk
                hooks.append(lin.register_forward_hook(_mk(entries)))

        try:
            out_m = self.model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
            mix_reply = self.tokenizer.decode(out_m[0][ids.shape[1]:], skip_special_tokens=True).split("\nUser:", 1)[0].strip()
            # Live KL drift on 3 general-knowledge anchors
            kls = []
            for ap, pref in zip(self._kl_anchors, self.anchor_ref_probs):
                aids = self.tokenizer(f"User: {ap}\nAssistant:", return_tensors="pt")["input_ids"].to(self.device)
                lp = F.log_softmax(self.model(input_ids=aids).logits[0, -1].float(), dim=-1)
                pr = pref.clamp(min=1e-12)
                kls.append(float((pr * (torch.log(pr) - lp)).sum().item() / math.log(2.0)))
            kl_drift = round(float(np.mean(kls)), 4) if kls else 0.0
        finally:
            for hk in hooks:
                hk.remove()

        return {
            "schema_version": "cortex.weight_mix.v7.0.0",
            "prompt": prompt,
            "circuit_only": circuit_only,
            "alphas": {c: round(float(alphas.get(c, 0.0)), 3) for c in self.donor_pool},
            "base_reply": base_reply,
            "mixed_reply": mix_reply,
            "changed": base_reply != mix_reply,
            "live_kl_drift_bits": kl_drift,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    @torch.no_grad()
    def fold_and_export(self, alphas: dict[str, float], circuit_only: bool = True) -> dict[str, Any]:
        """Fold W_own + sum alpha_d * DeltaW_d into a standalone zero-cost model copy and verify parity!"""
        from pathlib import Path
        t0 = time.perf_counter()
        active_layers = {0, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23} if circuit_only else set(range(self.n_layers))
        out_dir = Path(__file__).resolve().parent.parent / "data" / "forge_models" / "v7_folded_custom"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Compute exact gated reference logit on warm model
        test_ids = self.tokenizer("User: What is 37 x 19?\nAssistant:", return_tensors="pt")["input_ids"].to(self.device)
        active_donors = [(c, float(alphas.get(c, 0.0))) for c in self.donor_pool if abs(float(alphas.get(c, 0.0))) > 1e-4]
        hooks = []
        for l in active_layers:
            if l >= self.n_layers:
                continue
            for mod_name in ("q_proj", "v_proj", "gate_proj", "down_proj"):
                entries = [(self.donor_pool[c][(l, mod_name)], av) for c, av in active_donors if (l, mod_name) in self.donor_pool[c]]
                if not entries:
                    continue
                lin = self._get_submod(l, mod_name)
                def _mk(ent_list):
                    def _hk(_m, inp, out):
                        x = inp[0].float()
                        add = torch.zeros_like(out, dtype=torch.float32)
                        for (A, B, sc), av in ent_list:
                            add.add_(F.linear(F.linear(x, A), B), alpha=av * sc)
                        return out + add.to(out.dtype)
                    return _hk
                hooks.append(lin.register_forward_hook(_mk(entries)))
        try:
            lg_gated = self.model(input_ids=test_ids).logits[0, -1].float().cpu()
        finally:
            for hk in hooks:
                hk.remove()

        # Fold cleanly into a fresh copy, verify logit parity, save folded weights + receipt
        m_fold = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.float32)
        for l in active_layers:
            if l >= self.n_layers:
                continue
            for mod_name in ("q_proj", "v_proj", "gate_proj", "down_proj"):
                layer = m_fold.model.layers[l]
                lin = getattr(layer.self_attn, mod_name) if mod_name in ("q_proj", "v_proj") else getattr(layer.mlp, mod_name)
                delta = torch.zeros_like(lin.weight, dtype=torch.float32)
                for c, av in active_donors:
                    if (l, mod_name) in self.donor_pool[c]:
                        A, B, sc = self.donor_pool[c][(l, mod_name)]
                        delta.add_(B.cpu() @ A.cpu(), alpha=av * sc)
                lin.weight.add_(delta)
        lg_folded = m_fold(input_ids=test_ids).logits[0, -1].float().cpu()
        max_diff = float((lg_gated - lg_folded).abs().max().item())
        m_fold.save_pretrained(str(out_dir))
        self.tokenizer.save_pretrained(str(out_dir))
        del m_fold
        return {
            "ok": True,
            "export_dir": "data/forge_models/v7_folded_custom",
            "circuit_only": circuit_only,
            "alphas": {c: round(float(alphas.get(c, 0.0)), 3) for c in self.donor_pool},
            "max_logit_diff": round(max_diff, 7),
            "zero_cost_verified": max_diff < 1e-3,
            "elapsed_s": round(time.perf_counter() - t0, 2),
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
                    "donor_pool": list(ENGINE.donor_pool.keys()),
                }
            )
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        assert ENGINE is not None
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(min(n, 131072)).decode("utf-8")) if n > 0 else {}
        if self.path.startswith("/mix/generate"):
            res = ENGINE.mix_generate(
                prompt=str(req.get("prompt", "")),
                alphas=req.get("alphas") or {},
                circuit_only=bool(req.get("circuit_only", True)),
                max_new_tokens=max(8, min(int(req.get("max_new_tokens", 44)), 96)),
            )
            self._send(res)
            return
        if self.path.startswith("/mix/fold"):
            res = ENGINE.fold_and_export(
                alphas=req.get("alphas") or {},
                circuit_only=bool(req.get("circuit_only", True)),
            )
            self._send(res)
            return
        if not self.path.startswith("/generate"):
            self._send({"error": "Not found"}, 404)
            return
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
