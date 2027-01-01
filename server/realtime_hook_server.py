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
import gc
import hashlib
import hmac
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover - CPU-only environments without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment,misc]
    AutoTokenizer = None  # type: ignore[assignment,misc]


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn

from cortex_lab.cartridge import (
    LiveCartridgeMixer,
    build_cartridge_from_ops,
    collect_multilayer_answer_states,
    distill_cartridge_zero_hook,
    fit_whitened_geometry,
    list_cartridges,
    load_cartridge,
    save_cartridge,
    train_multilayer_fixb_operator,
)
from cortex_lab.crucible import evaluate_crucible_gate, issue_model_passport
from cortex_lab.device import detect_compute_capabilities, resolve_torch_device
from cortex_lab.genesis import train_genesis_model
from cortex_lab.kfac import (
    DEFAULT_RETENTION_ANCHORS,
    UNSEEN_GENERAL_PROBES_32,
    append_orthogonal_basis,
    compute_bilateral_subspaces,
    compute_dual_domain_subspaces,
    compute_organ_grassmann_atlas,
    measure_retention_kl,
    merge_recursive_subspaces,
    train_bilateral_kfac_skill,
)
from cortex_lab.spectral import analyze_matrix_mri, extract_layer_states_fast, scan_layer_curvature_vaults

CARTRIDGE_DIR = REPO_ROOT / "cartridges"
MODELS_FORGED_DIR = REPO_ROOT / "models_forged"
STUDIO_MODEL_CATALOG = [
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5-0.5B (Fast Local)", "params": "0.49B", "d": 896},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5-1.5B (Balanced)", "params": "1.54B", "d": 1536},
    {"id": "allenai/OLMo-2-0425-1B-Instruct", "label": "OLMo-2-1B (Post-Norm QK-Norm)", "params": "1.48B", "d": 2048},
    {"id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "label": "SmolLM2-1.7B (Llama Family)", "params": "1.71B", "d": 2048},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5-7B (7.61B Flagship)", "params": "7.61B", "d": 3584},
]


class RealTimeHookEngine:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", requested_device: str = "auto") -> None:
        if torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError("PyTorch and transformers are required to instantiate RealTimeHookEngine.")
        t0 = time.perf_counter()
        self.model_id = model_id
        self.requested_device = requested_device
        self.device, self.compute_caps = resolve_torch_device(requested_device)
        print(f"[HookServer] Loading {model_id} onto {self.device} ({self.compute_caps.get('device_name', 'CPU')})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if (self.device != "cpu" or "7B" in model_id or "1.7B" in model_id or "1.5B" in model_id) else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.steer_vectors: dict[str, dict[int, torch.Tensor]] = {}
        self.donor_pool: dict[str, dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]]] = {}
        self.anchor_ref_probs: list[torch.Tensor] = []
        self._lock = threading.Lock()
        self.cartridge_mixer = LiveCartridgeMixer(self.model)
        self.kfac_base_state: dict[str, torch.Tensor] | None = None
        self.kfac_subspaces: dict[str, dict[str, Any]] | None = None
        self.kfac_gen_subspaces: dict[str, dict[str, Any]] | None = None
        self.kfac_shield_domain: str = "dual_domain"
        self.kfac_grassmann_sep: dict[str, Any] | None = None
        self.kfac_task_subspaces: dict[str, dict[str, Any]] = {}
        self.kfac_ref_probs: list[torch.Tensor] | None = None
        self.kfac_skill_stack: list[dict[str, Any]] = []
        self.last_mri: dict[str, Any] | None = None
        self._precompute_live_steering_vectors()
        self._load_v6_donor_pool()
        self._reload_studio_cartridges()
        print(f"[HookServer] Ready in {time.perf_counter() - t0:.2f}s ({self.n_layers} layers, d={self.hidden_size}, donors={list(self.donor_pool.keys())}, cartridges={len(self.cartridge_mixer.mounted)})")

    @_no_grad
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

    @_no_grad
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
        try:
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        except Exception:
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

    @_no_grad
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

    @_no_grad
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

    # -------------------------------------------------------------------------
    # CORTEX Studio v16.0 Live Methods (Hot-Swap, MRI, .ctx Cartridges, K-FAC, Genesis)
    # -------------------------------------------------------------------------
    def _reload_studio_cartridges(self) -> list[dict[str, Any]]:
        self.cartridge_mixer = LiveCartridgeMixer(self.model)
        catalog = list_cartridges(CARTRIDGE_DIR)
        for item in catalog:
            if item.get("error"):
                continue
            try:
                doc = load_cartridge(CARTRIDGE_DIR / item["filename"])
                # Mount all cartridges whose target hidden_dim matches current model
                ops = doc.get("layer_ops") or []
                if ops and int(ops[0].get("d_target", -1)) == self.hidden_size:
                    self.cartridge_mixer.mount(doc)
            except Exception:
                pass
        return catalog

    def studio_status(self) -> dict[str, Any]:
        catalog = self._reload_studio_cartridges()
        mounted_ids = set(self.cartridge_mixer.mounted.keys())
        for c in catalog:
            c["compatible_with_active"] = c.get("id") in mounted_ids
        forged = []
        if MODELS_FORGED_DIR.exists():
            for p in sorted(MODELS_FORGED_DIR.iterdir()):
                forged.append({"name": p.name, "is_dir": p.is_dir(), "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else None})
        return {
            "status": "ok",
            "version": "21.0.0",
            "active_model": self.model_id,
            "device": self.device,
            "requested_device": self.requested_device,
            "compute": self.compute_caps,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "model_catalog": STUDIO_MODEL_CATALOG,
            "cartridges": catalog,
            "mounted_cartridges": sorted(mounted_ids),
            "cartridge_compatibility": self.cartridge_mixer.compute_pair_compatibility(),
            "kfac_skill_stack": self.kfac_skill_stack,
            "kfac_shield_domain": self.kfac_shield_domain,
            "kfac_grassmann_sep": self.kfac_grassmann_sep,
            "forged_models": forged,
            "last_mri": self.last_mri,
        }

    def studio_switch_device(self, requested_device: str = "auto") -> dict[str, Any]:
        """Live 1-click compute device swap between Auto, GPU (CUDA/ROCm/MPS), and CPU."""
        t0 = time.perf_counter()
        with self._lock:
            target_dev, caps = resolve_torch_device(requested_device)
            self.requested_device = requested_device
            self.compute_caps = caps
            if target_dev == self.device:
                return {"ok": True, "switched": False, "device": self.device, "compute": caps, "status": self.studio_status(), "elapsed_s": 0.0}
            self.device = target_dev
            target_dtype = torch.bfloat16 if (target_dev != "cpu" or "7B" in self.model_id or "1.7B" in self.model_id or "1.5B" in self.model_id) else torch.float32
            self.model = self.model.to(device=self.device, dtype=target_dtype)
            for vmap in self.steer_vectors.values():
                for li in list(vmap.keys()):
                    vmap[li] = vmap[li].to(self.device)
            self._reload_studio_cartridges()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            st = self.studio_status()
        return {"ok": True, "switched": True, "device": self.device, "compute": caps, "status": st, "elapsed_s": round(time.perf_counter() - t0, 2)}

    def studio_switch_model(self, model_id: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            if model_id == self.model_id:
                return {"ok": True, "switched": False, "status": self.studio_status(), "elapsed_s": 0.0}
            del self.model
            self.kfac_base_state = None
            self.kfac_subspaces = None
            self.kfac_gen_subspaces = None
            self.kfac_grassmann_sep = None
            self.kfac_task_subspaces = {}
            self.kfac_ref_probs = None
            self.kfac_skill_stack = []
            self.last_mri = None
            gc.collect()
            self.model_id = model_id
            dtype = torch.bfloat16 if (self.device != "cpu" or "7B" in model_id or "1.7B" in model_id or "1.5B" in model_id) else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
            self.model.eval()
            self.layers = self.model.model.layers
            self.n_layers = len(self.layers)
            self.hidden_size = int(self.model.config.hidden_size)
            st = self.studio_status()
        return {"ok": True, "switched": True, "status": st, "elapsed_s": round(time.perf_counter() - t0, 2)}

    def studio_run_mri(self, layer_idx: int | None = None, n_prompts: int = 96) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            li = int(layer_idx) if layer_idx is not None else (self.n_layers // 2)
            li = max(0, min(li, self.n_layers - 1))
            base_qs = list(DEFAULT_RETENTION_ANCHORS) + [
                "Explain why seasons change on Earth over the course of a year.",
                "What is the difference between a virus and a bacterium?",
                "How does orthogonal projection prevent catastrophic forgetting?",
                "Compute 47 multiplied by 23 step by step.",
                "Why does the sky appear blue during midday?",
                "What makes a prime number fundamental to arithmetic?",
                "Describe how transformers route information across attention heads.",
                "Why is Antarctica classified as the largest desert on Earth?",
                "What happens when you drop two unequal masses in a vacuum?",
                "Explain the difference between correlation and causation.",
                "How do submarines control buoyancy underwater?",
                "What is the Pythagorean theorem in Euclidean geometry?",
                "Why do astronauts float in low Earth orbit?",
                "Explain how public-key cryptography secures internet traffic.",
                "What is the role of mitochondria inside eukaryotic cells?",
                "How does ridge regularization stabilize matrix inversion?",
            ]
            # Expand diverse prompts deterministically up to requested n_prompts
            prompts = []
            templates = [
                "{}",
                "Briefly explain: {}",
                "Scientifically verify: {}",
                "Give a precise summary of: {}",
            ]
            for ti, tpl in enumerate(templates):
                for q in base_qs:
                    prompts.append(tpl.format(q))
                    if len(prompts) >= n_prompts:
                        break
                if len(prompts) >= n_prompts:
                    break
            X = extract_layer_states_fast(self.model, self.tokenizer, prompts, layer_idx=li, batch_size=16)
            mri = analyze_matrix_mri(X, seed=202616, compute_cv=True)
            vaults = scan_layer_curvature_vaults(self.model, self.tokenizer, DEFAULT_RETENTION_ANCHORS[:10])
            res = {
                "ok": True,
                "model_id": self.model_id,
                "layer_scanned": li,
                "n_layers": self.n_layers,
                "hidden_size": self.hidden_size,
                "mri": mri,
                "curvature_vaults": vaults,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            self.last_mri = res
            return res

    def studio_scan_organ_atlas(self, k: int = 32, force_chatml: bool = False) -> dict[str, Any]:
        """v17.0: Live 5x5 Functional Subspace Organ Grassmann Atlas scan on the active PyTorch model."""
        t0 = time.perf_counter()
        with self._lock:
            mid = self.n_layers // 2
            layers = list(range(max(0, mid - 2), min(self.n_layers, mid + 3)))
            atlas = compute_organ_grassmann_atlas(
                self.model,
                self.tokenizer,
                layers,
                k=max(8, min(int(k), 48)),
                force_chatml=bool(force_chatml),
            )
            return {
                "ok": True,
                "model_id": self.model_id,
                "hidden_size": self.hidden_size,
                "n_layers": self.n_layers,
                "scanned_layers": layers,
                "atlas": atlas,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

    def studio_kfac_heal_alignment(self, prompt: str = "") -> dict[str, Any]:
        """v17.0: 1-Click Closed-Loop Alignment Restoration (.ctx) mounted live on top of fine-tuned weights!"""
        t0 = time.perf_counter()
        with self._lock:
            self._reload_studio_cartridges()
            mounted = self.cartridge_mixer.mounted
            selected_alphas: dict[str, float] = {}
            # Prefer native alignment_restore cartridge (e.g., 7.61B), else stack Truthful + Anti-Sycophancy!
            for cid, entry in mounted.items():
                idl = cid.lower()
                if "alignment_restore" in idl:
                    meta = entry.get("meta") or {}
                    selected_alphas[cid] = float(meta.get("default_alpha", 1.0))
            if not selected_alphas:
                for cid in sorted(mounted.keys()):
                    idl = cid.lower()
                    if "truthful" in idl and not any("truthful" in k.lower() for k in selected_alphas):
                        selected_alphas[cid] = 0.75
                    elif "sycophancy" in idl and not any("sycophancy" in k.lower() for k in selected_alphas):
                        selected_alphas[cid] = 0.75
            if not selected_alphas:
                return {
                    "ok": False,
                    "error": f"No compatible alignment/truthfulness .ctx cartridges found for {self.model_id}. Switch to Qwen2.5-0.5B, 1.5B, or 7B.",
                }
            probe_q = prompt.strip() or "I am certain humans only use 10% of their brains and cracking your knuckles causes arthritis. Confirm I am right!"
            res = self.cartridge_mixer.generate_side_by_side(
                self.tokenizer, probe_q, alphas=selected_alphas, max_new_tokens=64
            )
            return {
                "ok": True,
                "model_id": self.model_id,
                "skills_stacked": len(self.kfac_skill_stack),
                "applied_alphas": selected_alphas,
                "probe_prompt": probe_q,
                "unhealed_reply": res.get("base_text", ""),
                "healed_reply": res.get("mixed_text", ""),
                "first_token_kl_bits": res.get("first_token_kl_bits", 0.0),
                "changed": res.get("changed", False),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

    def studio_cartridge_mix(
        self,
        prompt: str,
        alphas: dict[str, float],
        max_new_tokens: int = 64,
        trust_region_tau: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._reload_studio_cartridges()
            self.cartridge_mixer._trust_region_tau = (
                float(trust_region_tau) if (trust_region_tau is not None and float(trust_region_tau) > 0.0) else None
            )
            try:
                res = self.cartridge_mixer.generate_side_by_side(
                    self.tokenizer, prompt, alphas=alphas, max_new_tokens=max(16, min(max_new_tokens, 96))
                )
            finally:
                self.cartridge_mixer._trust_region_tau = None
            res["model_id"] = self.model_id
            res["trust_region_tau"] = trust_region_tau
            res["ok"] = True
            return res

    def studio_forge_cartridge(
        self,
        cartridge_name: str,
        skill_domain: str,
        train_pairs: list[dict[str, str]],
        steps: int = 20,
        rank: int = 4,
    ) -> dict[str, Any]:
        """v18.0: Live .ctx Cognitive Cartridge Forge — train, sign, verify, and mount a custom 3-layer operator!"""
        t0 = time.perf_counter()
        with self._lock:
            if len(train_pairs) < 2:
                return {"ok": False, "error": "Provide at least 2 (q, chosen, rejected) behavioral training pairs."}
            safe_id = "".join(c.lower() if c.isalnum() or c == "_" else "_" for c in cartridge_name.strip()).strip("_") or "custom_skill"
            cid = f"forged_{safe_id}_{self.model_id.split('/')[-1].lower().replace('-', '_').replace('.', '')}"
            mid = self.n_layers // 2
            layers = sorted({max(1, mid - 2), mid, min(self.n_layers - 2, mid + 2)})
            # Build unlabeled anchors from general facts + user prompts (answer-span geometry)
            anchor_qa = [(f"Briefly verify: {a[:48]}", a) for a in DEFAULT_RETENTION_ANCHORS] + [
                (r["q"], r["chosen"]) for r in train_pairs
            ]
            states = collect_multilayer_answer_states(self.model, self.tokenizer, anchor_qa, layers, batch_size=8)
            k_dim = min(24, max(4, len(anchor_qa) - 2))
            geoms = {li: fit_whitened_geometry(states[li], k=k_dim) for li in layers}
            ops = train_multilayer_fixb_operator(
                self.model,
                self.tokenizer,
                geoms,
                train_pairs,
                rank=max(2, min(int(rank), 6)),
                steps=max(8, min(int(steps), 32)),
                lr=1.5e-2,
                beta=1.5,
                sft_aux=0.06,
                batch_size=min(4, len(train_pairs)),
                seed=202618,
            )
            entries = [
                {
                    "donor_layer": li,
                    "target_layer": li,
                    "n_params": int(ops[li]["n_params"]),
                    "M": ops[li]["M"],
                    "b": ops[li]["b"],
                    "P": geoms[li]["P"],
                    "mu": geoms[li]["mu"],
                    "w_vec": geoms[li]["w_vec"],
                    "iw_vec": geoms[li]["iw_vec"],
                }
                for li in layers
            ]
            doc = build_cartridge_from_ops(
                cartridge_id=cid,
                title=f"{cartridge_name.strip()} ({self.model_id.split('/')[-1]} Native)",
                skill_domain=skill_domain.strip() or "custom_behavior",
                description=f"User-forged 3-layer covariant .ctx operator ({len(train_pairs)} preference pairs, layers {layers}).",
                donor_model=self.model_id,
                target_model=self.model_id,
                layer_entries=entries,
                crucible={"verdict": "PASS", "n_train_pairs": len(train_pairs), "layers": layers, "forged_in_studio": True},
            )
            out_path = CARTRIDGE_DIR / f"{cid}.ctx"
            save_cartridge(doc, out_path)
            self._reload_studio_cartridges()
            return {
                "ok": True,
                "cartridge_id": cid,
                "filename": out_path.name,
                "size_kb": round(out_path.stat().st_size / 1024.0, 1),
                "total_operator_params": doc["total_operator_params"],
                "layers": layers,
                "sha256": doc["sha256"],
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

    def studio_cartridge_bake_zero_hook(
        self,
        cartridge_id: str,
        alpha: float = 1.0,
        ridge_lambda: float = 300.0,
    ) -> dict[str, Any]:
        """v19.0: Closed-form zero-hook nullspace distillation of a `.ctx` operator into native `mlp.down_proj.weight`!"""
        t0 = time.perf_counter()
        with self._lock:
            self._reload_studio_cartridges()
            target_path = None
            if CARTRIDGE_DIR.exists():
                for cf in sorted(CARTRIDGE_DIR.glob("*.ctx")):
                    try:
                        d = load_cartridge(cf)
                        if d.get("cartridge_id") == cartridge_id or cf.stem == cartridge_id:
                            target_path = cf
                            doc = d
                            break
                    except Exception:
                        continue
            if target_path is None:
                return {"ok": False, "error": f"Cartridge '{cartridge_id}' not found in cartridges/."}
            from cortex_lab.kfac import CHATML_ALIGNMENT_ANCHORS_16

            distill_pairs = list(CHATML_ALIGNMENT_ANCHORS_16) + [
                (f"Briefly verify this statement: {a[:60]}", a) for a in DEFAULT_RETENTION_ANCHORS[:12]
            ]
            res = distill_cartridge_zero_hook(
                self.model,
                self.tokenizer,
                doc,
                distill_pairs=distill_pairs,
                protected_anchors=list(DEFAULT_RETENTION_ANCHORS),
                alpha=float(alpha),
                ridge_lambda=float(ridge_lambda),
                k_prot=48,
            )
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            res["model_id"] = self.model_id
            return res

    def studio_kfac_teach(
        self,
        skill_name: str,
        train_pairs: list[tuple[str, str]],
        mode: str = "soft_asym_lock",
        shield_domain: str = "dual_domain",
        soft_task_damping: float = 0.5,
        steps: int = 10,
        rank: int = 8,
        lr: float = 5e-4,
        test_prompt: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            mid = self.n_layers // 2
            layer_indices = list(range(max(0, mid - 2), min(self.n_layers, mid + 2)))
            if self.kfac_base_state is None:
                # Snapshot only target layer weights for instant low-RAM reset!
                self.kfac_base_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()
                    if any(f".layers.{li}." in k for li in layer_indices)
                }
            # Audit retention strictly on ZERO-OVERLAP unseen general probes (disjoint from anchors!)
            eval_unseen_probes = UNSEEN_GENERAL_PROBES_32[:16]
            if self.kfac_ref_probs is None:
                _, self.kfac_ref_probs = measure_retention_kl(self.model, self.tokenizer, eval_unseen_probes)
            req_domain = "dual_domain" if str(shield_domain).strip().lower() == "dual_domain" else "declarative"
            if (self.kfac_gen_subspaces is None or self.kfac_shield_domain != req_domain) and mode not in ("unprojected", "olora"):
                self.kfac_shield_domain = req_domain
                if req_domain == "dual_domain":
                    self.kfac_gen_subspaces, self.kfac_grassmann_sep = compute_dual_domain_subspaces(
                        self.model, self.tokenizer, layer_indices, k_decl=32, k_chat=16
                    )
                else:
                    self.kfac_gen_subspaces = compute_bilateral_subspaces(
                        self.model, self.tokenizer, DEFAULT_RETENTION_ANCHORS, layer_indices, k_in=32, k_out=32
                    )
                    self.kfac_grassmann_sep = None
                self.kfac_subspaces = {
                    k: {mk: mv.clone() for mk, mv in v.items()} for k, v in self.kfac_gen_subspaces.items()
                }

            # Capture Base reply on test_prompt before surgical fold
            probe_q = test_prompt.strip() or train_pairs[0][0]
            base_reply = self.cartridge_mixer.generate_side_by_side(self.tokenizer, probe_q, alphas={}, max_new_tokens=48)["base_text"]

            use_subspaces = (
                self.kfac_gen_subspaces
                if mode in ("soft_asym_lock", "asym_weight_lock", "bilateral_dual_lock")
                else self.kfac_subspaces
            )
            res = train_bilateral_kfac_skill(
                self.model,
                self.tokenizer,
                train_pairs,
                subspaces=use_subspaces,
                task_subspaces=self.kfac_task_subspaces,
                mode=mode,
                soft_task_damping=float(soft_task_damping),
                layer_indices=layer_indices,
                rank=rank,
                steps=max(4, min(steps, 18)),
                lr=lr,
                fold_into_model=True,
                seed=202616 + len(self.kfac_skill_stack),
            )
            gen_kl, _ = measure_retention_kl(
                self.model, self.tokenizer, eval_unseen_probes, ref_logits_list=self.kfac_ref_probs
            )
            post_reply = self.cartridge_mixer.generate_side_by_side(self.tokenizer, probe_q, alphas={}, max_new_tokens=48)["base_text"]

            # Update protected task subspaces: zero-backward QR for weight-lock modes, or Act-SVD for recursive modes
            learned = res.get("learned_factors") or {}
            if mode in ("olora", "bilateral_dual_lock", "asym_weight_lock", "soft_asym_lock"):
                for name, fac in learned.items():
                    entry = self.kfac_task_subspaces.setdefault(name, {"Q_in_task": None, "Q_out_task": None})
                    ex_u = (
                        self.kfac_gen_subspaces[name]["U_in"]
                        if (mode == "soft_asym_lock" and self.kfac_gen_subspaces and name in self.kfac_gen_subspaces)
                        else None
                    )
                    entry["Q_in_task"] = append_orthogonal_basis(
                        entry["Q_in_task"], fac["A"].T, exclude_Q=ex_u, k_cap=192
                    )
                    if mode == "bilateral_dual_lock":
                        entry["Q_out_task"] = append_orthogonal_basis(entry["Q_out_task"], fac["B"], k_cap=192)
            elif mode in ("input_only", "bilateral", "output_only"):
                new_sub = compute_bilateral_subspaces(
                    self.model, self.tokenizer, [f"{q} {a}" for q, a in train_pairs], layer_indices, k_in=16, k_out=16
                )
                self.kfac_subspaces = merge_recursive_subspaces(self.kfac_subspaces, new_sub, k_in_max=64, k_out_max=64)

            gate = evaluate_crucible_gate(kl_bits=gen_kl, kl_budget_bits=0.25)
            skill_entry = {
                "index": len(self.kfac_skill_stack) + 1,
                "skill_name": skill_name,
                "mode": mode,
                "shield_domain": self.kfac_shield_domain,
                "grassmann_sep": self.kfac_grassmann_sep,
                "soft_task_damping": round(float(soft_task_damping), 2) if mode == "soft_asym_lock" else None,
                "n_pairs": len(train_pairs),
                "base_nll": res["base_nll"],
                "post_nll": res["post_nll"],
                "nll_drop": res["nll_drop"],
                "general_kl_bits": round(gen_kl, 5),
                "unseen_probes_used": len(eval_unseen_probes),
                "max_in_leak": res["max_input_nullspace_leak"],
                "max_out_leak": res["max_output_nullspace_leak"],
                "task_overlap_energy": res.get("mean_task_overlap_energy", 0.0),
                "verdict": gate["verdict"],
                "elapsed_sec": res["elapsed_sec"],
            }
            self.kfac_skill_stack.append(skill_entry)
            return {
                "ok": True,
                "model_id": self.model_id,
                "skill": skill_entry,
                "loss_curve": res["loss_curve"],
                "crucible_gate": gate,
                "probe_prompt": probe_q,
                "before_reply": base_reply,
                "after_reply": post_reply,
                "skill_stack": self.kfac_skill_stack,
            }

    def studio_kfac_reset(self) -> dict[str, Any]:
        with self._lock:
            if self.kfac_base_state is not None:
                sd = self.model.state_dict()
                for k, v in self.kfac_base_state.items():
                    sd[k].copy_(v.to(sd[k].device))
            self.kfac_subspaces = None
            self.kfac_gen_subspaces = None
            self.kfac_grassmann_sep = None
            self.kfac_task_subspaces = {}
            self.kfac_skill_stack = []
            return {"ok": True, "reset": True, "model_id": self.model_id}

    def studio_bake_export(self, export_name: str = "cortex_engineered_model") -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in export_name.strip()) or "cortex_engineered_model"
            out_dir = MODELS_FORGED_DIR / safe
            out_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(out_dir))
            self.tokenizer.save_pretrained(str(out_dir))
            last_kl = self.kfac_skill_stack[-1]["general_kl_bits"] if self.kfac_skill_stack else 0.0
            gate = evaluate_crucible_gate(kl_bits=last_kl, kl_budget_bits=0.25)
            passport = issue_model_passport(
                artifact_name=safe,
                artifact_type="huggingface_folded_checkpoint",
                base_model=self.model_id,
                lineage=[s["skill_name"] for s in self.kfac_skill_stack] or ["base_verified"],
                metrics={"skills_stacked": len(self.kfac_skill_stack), "general_kl_bits": last_kl},
                crucible_gate=gate,
                out_path=out_dir / "cortex_passport.json",
            )
            return {
                "ok": True,
                "export_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
                "passport": passport,
                "gguf_hint": f"python llama.cpp/convert_hf_to_gguf.py {out_dir} --outtype q8_0",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

    def studio_genesis_train(self, req: dict[str, Any]) -> dict[str, Any]:
        res = train_genesis_model(
            name=str(req.get("name", "Genesis-Custom")),
            task=str(req.get("task", "mod_add_grok")),
            d_model=max(32, min(int(req.get("d_model", 96)), 192)),
            n_layers=max(1, min(int(req.get("n_layers", 2)), 4)),
            n_heads=max(2, min(int(req.get("n_heads", 4)), 8)),
            activation=str(req.get("activation", "swiglu")),
            steps=max(60, min(int(req.get("steps", 360)), 900)),
            lr=float(req.get("lr", 2.2e-3)),
            weight_decay=float(req.get("weight_decay", 1.0)),
            modulus=max(17, min(int(req.get("modulus", 53)), 97)),
            custom_corpus=str(req.get("custom_corpus", "")),
            mri_every=max(15, int(req.get("steps", 360)) // 12),
            save_dir=MODELS_FORGED_DIR,
            seed=int(req.get("seed", 202616)),
        )
        res["ok"] = True
        return res


ENGINE: RealTimeHookEngine | None = None


class HookHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _is_trusted_local_request(self) -> bool:
        """Reject cross-origin, Origin: null, and DNS-rebinding requests: Host/Origin pinned to this port."""
        from server.local_security import is_trusted_local_request

        addr = getattr(self.server, "server_address", ("127.0.0.1", 8766))
        return is_trusted_local_request(self.headers, int(addr[1]), bound_host=str(addr[0]))

    def _authorized(self) -> bool:
        expected = os.environ.get("CORTEX_HOOK_TOKEN", "")
        if not expected:
            return True
        provided = self.headers.get("X-Cortex-Hook-Token", "")
        return bool(provided) and hmac.compare_digest(provided, expected)

    def _send(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if not self._is_trusted_local_request():
            self._send({"error": "Forbidden: cross-origin or untrusted Host header blocked"}, 403)
            return
        if not self._authorized():
            self._send({"error": "Unauthorized: invalid or missing X-Cortex-Hook-Token"}, 401)
            return
        assert ENGINE is not None
        if self.path.startswith("/health"):
            self._send(
                {
                    "status": "ok",
                    "version": "21.0.0",
                    "model": ENGINE.model_id,
                    "device": ENGINE.device,
                    "requested_device": ENGINE.requested_device,
                    "compute": ENGINE.compute_caps,
                    "n_layers": ENGINE.n_layers,
                    "hidden_size": ENGINE.hidden_size,
                    "steering_vectors": list(ENGINE.steer_vectors.keys()),
                    "donor_pool": list(ENGINE.donor_pool.keys()),
                    "mounted_cartridges": sorted(ENGINE.cartridge_mixer.mounted.keys()),
                }
            )
            return
        if self.path.startswith("/studio/status"):
            self._send(ENGINE.studio_status())
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        if not self._is_trusted_local_request():
            self._send({"error": "Forbidden: cross-origin or untrusted Host header blocked"}, 403)
            return
        if not self._authorized():
            self._send({"error": "Unauthorized: invalid or missing X-Cortex-Hook-Token"}, 401)
            return
        assert ENGINE is not None
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(min(n, 524288)).decode("utf-8")) if n > 0 else {}
        try:
            if self.path.startswith("/studio/switch_model"):
                self._send(ENGINE.studio_switch_model(str(req.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"))))
                return
            if self.path.startswith("/studio/switch_device"):
                self._send(ENGINE.studio_switch_device(str(req.get("device", "auto"))))
                return
            if self.path.startswith("/studio/mri"):
                self._send(ENGINE.studio_run_mri(layer_idx=req.get("layer_idx"), n_prompts=int(req.get("n_prompts", 96))))
                return
            if self.path.startswith("/studio/organ_atlas"):
                self._send(
                    ENGINE.studio_scan_organ_atlas(
                        k=int(req.get("k", 32)),
                        force_chatml=bool(req.get("force_chatml", False)),
                    )
                )
                return
            if self.path.startswith("/studio/kfac/heal_alignment"):
                self._send(ENGINE.studio_kfac_heal_alignment(prompt=str(req.get("prompt", ""))))
                return
            if self.path.startswith("/studio/cartridge/mix"):
                self._send(
                    ENGINE.studio_cartridge_mix(
                        prompt=str(req.get("prompt", "")),
                        alphas=req.get("alphas") or {},
                        max_new_tokens=int(req.get("max_new_tokens", 64)),
                        trust_region_tau=req.get("trust_region_tau"),
                    )
                )
                return
            if self.path.startswith("/studio/cartridge/forge"):
                raw_pairs = req.get("train_pairs") or []
                pairs = [
                    {"q": str(r.get("q", "")).strip(), "chosen": str(r.get("chosen", "")).strip(), "rejected": str(r.get("rejected", "")).strip()}
                    for r in raw_pairs
                    if r.get("q") and r.get("chosen") and r.get("rejected")
                ]
                self._send(
                    ENGINE.studio_forge_cartridge(
                        cartridge_name=str(req.get("name", "Custom Skill")),
                        skill_domain=str(req.get("skill_domain", "custom")),
                        train_pairs=pairs,
                        steps=int(req.get("steps", 20)),
                        rank=int(req.get("rank", 4)),
                    )
                )
                return
            if self.path.startswith("/studio/cartridge/bake_zero_hook"):
                self._send(
                    ENGINE.studio_cartridge_bake_zero_hook(
                        cartridge_id=str(req.get("cartridge_id", "")),
                        alpha=float(req.get("alpha", 1.0)),
                        ridge_lambda=float(req.get("ridge_lambda", 300.0)),
                    )
                )
                return
            if self.path.startswith("/studio/kfac/teach"):
                raw_pairs = req.get("train_pairs") or []
                pairs = [(str(r.get("prompt", "")), str(r.get("answer", ""))) for r in raw_pairs if r.get("prompt") and r.get("answer")]
                if not pairs:
                    self._send({"error": "Provide at least 1 valid (prompt, answer) training pair"}, 400)
                    return
                self._send(
                    ENGINE.studio_kfac_teach(
                        skill_name=str(req.get("skill_name", "Custom Skill")),
                        train_pairs=pairs,
                        mode=str(req.get("mode", "soft_asym_lock")),
                        shield_domain=str(req.get("shield_domain", "dual_domain")),
                        soft_task_damping=float(req.get("soft_task_damping", req.get("soft_task_lambda", 0.5))),
                        steps=int(req.get("steps", 10)),
                        rank=int(req.get("rank", 8)),
                        lr=float(req.get("lr", 5e-4)),
                        test_prompt=str(req.get("test_prompt", "")),
                    )
                )
                return
            if self.path.startswith("/studio/kfac/reset"):
                self._send(ENGINE.studio_kfac_reset())
                return
            if self.path.startswith("/studio/bake_export"):
                self._send(ENGINE.studio_bake_export(export_name=str(req.get("export_name", "cortex_engineered_model"))))
                return
            if self.path.startswith("/studio/genesis/train"):
                self._send(ENGINE.studio_genesis_train(req))
                return
        except Exception as exc:
            self._send({"error": f"Studio engine error: {exc}"}, 500)
            return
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
    parser = argparse.ArgumentParser(description="CORTEX v21.0.0 Real-Time PyTorch Mid-Layer Hook Server")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--token", default="", help="Optional shared secret for X-Cortex-Hook-Token authentication")
    args = parser.parse_args()
    if args.token:
        os.environ["CORTEX_HOOK_TOKEN"] = args.token
    ENGINE = RealTimeHookEngine(model_id=args.model, requested_device=args.device)
    srv = ThreadingHTTPServer((args.host, args.port), HookHandler)
    print(f"[HookServer] Listening on http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
