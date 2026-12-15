"""
CORTEX v31.0.0 — Execution-Verified Self-Training Engine (`cortex_lab.selfforge`)
=================================================================================
Fuses execution-verified self-training (`Write -> Execute/Verify -> Contrastive Train`)
with CORTEX's full glass-box continual-learning geometry:

  1. **Isolated Python Sandbox Execution (`verify_python_solution`)**:
     Runs model-generated candidate solutions in a bounded child process with strict
     wall-clock timeout (`timeout_s=2.5`) against ground-truth unit tests — zero human
     labels and zero LLM-judge hallucinations.
  2. **Coupled `Attention o_proj + MLP down_proj` Bilateral Nullspace Engine**:
     Protects BOTH routing (`self_attn.o_proj`) and memory (`mlp.down_proj`) with
     independent Set-A eviction-safe `float64` SVD thin-shell shields (`Q_gen_in`,
     `Q_gen_out`) PLUS **Post-Step Bilateral Subspace Retraction**:
         W <- W_0 + P_out (W - W_0) P_in
     eliminating the Adam Hadamard Preconditioning Nullspace Leak on every step.
  3. **Contrastive Execution-Verified Loss (`PASS` NLL + Hinge Margin vs. `FAIL`)**:
     Reinforces real passing solutions while pushing down actual self-generated bugs.
  4. **Disjoint `SplitAnchorRegressionGate` (Set B) + Rollback Replay Isolation +
     Periodic Spectral Sleep Consolidation + Post-Fold Stored-Weight Leak Audit.**
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cortex_lab.consolidation import (
    SplitAnchorRegressionGate,
    bilateral_project_grad,
    compress_schema_basis_weighted,
)
from cortex_lab.kfac import append_orthogonal_basis
from cortex_lab.pulseflow import PulseFlowGovernor


def extract_python_code(text: str, func_name: str | None = None) -> str:
    """Extract clean Python function source from a raw model completion."""
    raw = str(text or "").strip()
    m = re.search(r"```(?:python|py)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else raw
    if func_name:
        idx = code.find(f"def {func_name}")
        if idx >= 0:
            code = code[idx:]
    # Strip trailing explanation lines that start with plain prose after unindented blank line
    lines = code.splitlines()
    kept: list[str] = []
    seen_def = False
    for ln in lines:
        if ln.startswith("def ") or ln.startswith("from ") or ln.startswith("import "):
            seen_def = True
            kept.append(ln)
            continue
        if not seen_def:
            kept.append(ln)
            continue
        if ln.strip() == "" or ln.startswith(" ") or ln.startswith("\t") or ln.startswith("#") or ln.startswith("def ") or ln.startswith("class "):
            kept.append(ln)
        else:
            break
    return "\n".join(kept).strip()


def verify_python_solution(
    code: str,
    test_code: str,
    *,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """
    Execute candidate Python `code` + `test_code` inside an isolated subprocess with a hard
    timeout. Returns `{"passed": bool, "error": str, "elapsed_ms": float}`.
    """
    t0 = time.perf_counter()
    if not code or "def " not in code:
        return {"passed": False, "error": "no_function_def", "elapsed_ms": 0.0}
    script = f"{code}\n\n{test_code}\nprint('__CORTEX_PASS__')\n"
    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tf_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ok = proc.returncode == 0 and "__CORTEX_PASS__" in (proc.stdout or "")
        err = "" if ok else ((proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[-1][:160])
        return {"passed": bool(ok), "error": err, "elapsed_ms": elapsed_ms}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout", "elapsed_ms": round(timeout_s * 1000.0, 1)}
    except Exception as exc:
        return {"passed": False, "error": str(exc)[:160], "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.unlink(tf_path)
            except OSError:
                pass


@dataclass
class SelfForgeConfig:
    edit_layers: tuple[int, ...] = (14, 16, 18)
    target_mode: str = "coupled"  # "coupled" (attn.o_proj + mlp.down_proj) | "mlp_only"
    use_cortex_geometry: bool = True
    k_general_shield: int = 48
    k_skill_rank: int = 24
    k_in_cap: int = 320
    k_out_cap: int = 768
    sleep_every: int = 6
    sleep_schema_rank: int = 160
    sleep_epochs: int = 2
    steps_per_round: int = 10
    lr: float = 1.2e-4
    sleep_lr: float = 5.0e-5
    contrastive_beta: float = 0.25
    contrastive_margin: float = 0.35
    max_setB_delta_loss: float = 0.12
    max_seq_len: int = 224


def resolve_selfforge_targets(
    model: nn.Module,
    layers: tuple[int, ...],
    mode: str = "coupled",
) -> dict[str, nn.Linear]:
    """Resolve trainable linear modules (`o_proj` + `down_proj` when `coupled`, or `down_proj` only)."""
    out: dict[str, nn.Linear] = {}
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        for li in layers:
            layer = model.model.layers[li]
            if mode == "coupled" and hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
                out[f"L{li}.attn.o_proj"] = layer.self_attn.o_proj
            out[f"L{li}.mlp.down_proj"] = layer.mlp.down_proj
        return out
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        for li in layers:
            out[f"L{li}.mixer.out_proj"] = model.backbone.layers[li].mixer.out_proj
        return out
    raise ValueError(f"Unsupported architecture for CortexSelfForgeEngine: {type(model)}")


def _completion_mean_logprob(
    model: nn.Module,
    tokenizer,
    prompt: str,
    completion: str,
    device: str,
    max_len: int = 224,
) -> torch.Tensor:
    """Differentiable mean per-token log-probability of `completion` conditioned on `prompt`."""
    p_len = int(tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_len - 16)["input_ids"].shape[1])
    full_ids = tokenizer(prompt + completion, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
    logits = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
    lp = F.log_softmax(logits, dim=-1)
    tgt = full_ids[0, 1:]
    start = max(0, min(p_len - 1, tgt.shape[0] - 1))
    return lp[start:].gather(1, tgt[start:].unsqueeze(1)).squeeze(1).mean()


class CortexSelfForgeEngine:
    """
    Execution-verified continual self-training engine combining:
      - Ground-truth `PASS` vs `FAIL` trace learning
      - Coupled `self_attn.o_proj + mlp.down_proj` Bilateral Nullspace Retraction
      - Disjoint Set-B Rollback Gate with strict rollback replay isolation
      - Periodic Spectral Sleep Consolidation
      - Post-fold stored-weight nullspace leak auditing
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        *,
        config: SelfForgeConfig | None = None,
        device: str = "cpu",
        job_name: str = "cortex_selfforge",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config or SelfForgeConfig()
        self.device = device
        self.targets = resolve_selfforge_targets(model, self.cfg.edit_layers, self.cfg.target_mode)
        self.gate = SplitAnchorRegressionGate(max_delta_loss=self.cfg.max_setB_delta_loss)
        self.gov = PulseFlowGovernor(job_name, device=device, record_every=4)

        self.Q_gen_in: dict[str, torch.Tensor] = {}
        self.Q_gen_out: dict[str, torch.Tensor] = {}
        self.Q_in: dict[str, torch.Tensor] = {}
        self.Q_out: dict[str, torch.Tensor] = {}
        self.w_initial: dict[str, torch.Tensor] = {
            name: mod.weight.detach().float().cpu().clone() for name, mod in self.targets.items()
        }
        self.skill_cov_out: dict[str, list[torch.Tensor]] = {name: [] for name in self.targets}
        self.anchor_bank: list[tuple[str, str]] = []
        self.round_log: list[dict[str, Any]] = []
        self.sleep_log: list[dict[str, Any]] = []
        self._setB_texts: list[str] = []

    def _capture_act_grad(self, texts: list[str]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        acts: dict[str, list[torch.Tensor]] = {k: [] for k in self.targets}
        grads: dict[str, list[torch.Tensor]] = {k: [] for k in self.targets}
        handles = []
        for k, mod in self.targets.items():
            def _mk_f(key: str):
                return lambda _m, inp, _o: acts[key].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
            def _mk_b(key: str):
                return lambda _m, _gi, go: grads[key].append(go[0].detach().reshape(-1, go[0].shape[-1]).float().cpu())
            handles.append(mod.register_forward_hook(_mk_f(k)))
            handles.append(mod.register_full_backward_hook(_mk_b(k)))
        try:
            for txt in texts:
                ids = self.tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(self.device)
                self.model.zero_grad(set_to_none=True)
                self.model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        finally:
            for h in handles:
                h.remove()
        return (
            {k: torch.cat(acts[k], dim=0) for k in self.targets},
            {k: torch.cat(grads[k], dim=0) for k in self.targets},
        )

    @torch.inference_mode()
    def _eval_setB_loss(self, _m=None) -> float:
        torch.nn.Module.train(self.model, False)
        tot = 0.0
        for txt in self._setB_texts:
            ids = self.tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(self.device)
            tot += float(self.model(input_ids=ids, labels=ids, use_cache=False).loss.item())
        return tot / max(len(self._setB_texts), 1)

    def fit_general_shield(self, setA_texts: list[str], setB_texts: list[str]) -> dict[str, Any]:
        """Fit eviction-safe Set-A thin-shell locks for EVERY targeted module and lock Set B."""
        self.gate.assert_disjoint(setA_texts, setB_texts)
        self._setB_texts = list(setB_texts)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for mod in self.targets.values():
            mod.weight.requires_grad_(True)

        if self.cfg.use_cortex_geometry:
            acts, grads = self._capture_act_grad(setA_texts)
            for k in self.targets:
                _, _, Vtx = torch.linalg.svd(acts[k].double(), full_matrices=False)
                _, _, Vtg = torch.linalg.svd(grads[k].double(), full_matrices=False)
                ki = min(self.cfg.k_general_shield, Vtx.shape[0])
                ko = min(self.cfg.k_general_shield, Vtg.shape[0])
                self.Q_gen_in[k] = Vtx[:ki].T.float().contiguous()
                self.Q_gen_out[k] = Vtg[:ko].T.float().contiguous()
                self.Q_in[k] = self.Q_gen_in[k].clone()
                self.Q_out[k] = self.Q_gen_out[k].clone()

        base_loss = self._eval_setB_loss()
        return {
            "target_mode": self.cfg.target_mode,
            "n_target_modules": len(self.targets),
            "target_names": list(self.targets.keys()),
            "use_cortex_geometry": self.cfg.use_cortex_geometry,
            "base_setB_loss": round(base_loss, 5),
        }

    def audit_cumulative_stored_leak(self) -> dict[str, Any]:
        """Audit actual post-cast stored weight leak against Set-A general shields on every module."""
        if not self.cfg.use_cortex_geometry or not self.Q_gen_out:
            return {"mean_out_leak": None, "mean_in_leak": None, "per_module": {}}
        per_mod: dict[str, Any] = {}
        out_leaks: list[float] = []
        in_leaks: list[float] = []
        for k, mod in self.targets.items():
            w_now = mod.weight.detach().float().cpu()
            dW = w_now - self.w_initial[k]
            dw_norm = float(dW.norm().item())
            leak_out = float((self.Q_gen_out[k].T @ dW).norm().item() / max(dw_norm, 1e-12)) if dw_norm > 1e-12 else 0.0
            leak_in = float((dW @ self.Q_gen_in[k]).norm().item() / max(dw_norm, 1e-12)) if dw_norm > 1e-12 else 0.0
            aud = {
                "dw_frobenius_norm": round(dw_norm, 6),
                "out_nullspace_leak_ratio": round(leak_out, 6),
                "in_nullspace_leak_ratio": round(leak_in, 6),
            }
            per_mod[k] = aud
            out_leaks.append(leak_out)
            in_leaks.append(leak_in)
        return {
            "mean_out_leak": round(float(np.mean(out_leaks)), 6),
            "max_out_leak": round(float(np.max(out_leaks)), 6),
            "mean_in_leak": round(float(np.mean(in_leaks)), 6),
            "max_in_leak": round(float(np.max(in_leaks)), 6),
            "per_module": per_mod,
        }

    def train_verified_round(
        self,
        task_id: str,
        prompt: str,
        passed_code: str,
        failed_codes: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Train one execution-verified round on `(prompt, passed_code)` + optional contrastive
        `failed_codes`, applying coupled Bilateral Retraction + Disjoint Set-B Gate.
        """
        failed_list = [c for c in (failed_codes or []) if c and c.strip() != passed_code.strip()]
        params = [mod.weight for mod in self.targets.values()]
        w_snap = {k: mod.weight.detach().float().clone() for k, mod in self.targets.items()}

        if self.cfg.use_cortex_geometry:
            Qi_gpu = {k: self.Q_in[k].to(self.device, dtype=torch.float32) for k in self.targets}
            Qo_gpu = {k: self.Q_out[k].to(self.device, dtype=torch.float32) for k in self.targets}
        else:
            Qi_gpu, Qo_gpu = {}, {}

        opt = torch.optim.Adam(params, lr=self.cfg.lr)

        def _apply_step(_m=None):
            for step in range(self.cfg.steps_per_round):
                opt.zero_grad(set_to_none=True)
                lp_pos = _completion_mean_logprob(
                    self.model, self.tokenizer, prompt, passed_code, self.device, max_len=self.cfg.max_seq_len
                )
                loss = -lp_pos
                if failed_list and self.cfg.contrastive_beta > 0.0:
                    f_code = failed_list[step % len(failed_list)]
                    lp_neg = _completion_mean_logprob(
                        self.model, self.tokenizer, prompt, f_code, self.device, max_len=self.cfg.max_seq_len
                    )
                    hinge = F.relu(self.cfg.contrastive_margin - (lp_pos - lp_neg))
                    loss = loss + self.cfg.contrastive_beta * hinge
                loss.backward()

                if self.cfg.use_cortex_geometry:
                    with torch.no_grad():
                        for k, mod in self.targets.items():
                            if mod.weight.grad is not None:
                                g_p = bilateral_project_grad(mod.weight.grad.float(), Qi_gpu[k], Qo_gpu[k])
                                mod.weight.grad.copy_(g_p.to(mod.weight.dtype))
                opt.step()

                # Post-Step Bilateral Subspace Retraction (eliminates Adam Hadamard leak on BOTH o_proj & down_proj!)
                if self.cfg.use_cortex_geometry:
                    with torch.no_grad():
                        for k, mod in self.targets.items():
                            dw = mod.weight.detach().float() - w_snap[k]
                            dw_p = bilateral_project_grad(dw, Qi_gpu[k], Qo_gpu[k])
                            mod.weight.copy_((w_snap[k] + dw_p).to(mod.weight.dtype))

        if self.cfg.use_cortex_geometry:
            gate_rec = self.gate.evaluate_and_commit(self.model, _apply_step, self._eval_setB_loss, label=task_id)
        else:
            l_before = self._eval_setB_loss()
            _apply_step()
            l_after = self._eval_setB_loss()
            gate_rec = {
                "accepted": True,
                "loss_before": round(l_before, 5),
                "loss_after": round(l_after, 5),
                "delta_loss": round(l_after - l_before, 5),
            }

        # Strict rollback replay isolation: ONLY commit to anchor_bank & Q_in/Q_out if gate accepted!
        if gate_rec["accepted"]:
            self.anchor_bank.append((prompt, passed_code))
            if self.cfg.use_cortex_geometry:
                acts, grads = self._capture_act_grad([prompt + passed_code])
                for k in self.targets:
                    _, _, Vtx = torch.linalg.svd(acts[k].double(), full_matrices=False)
                    _, _, Vtg = torch.linalg.svd(grads[k].double(), full_matrices=False)
                    ki = min(self.cfg.k_skill_rank, Vtx.shape[0])
                    ko = min(self.cfg.k_skill_rank, Vtg.shape[0])
                    self.Q_in[k] = append_orthogonal_basis(
                        self.Q_in[k],
                        Vtx[:ki].T.float(),
                        k_cap=self.cfg.k_in_cap,
                    )
                    self.Q_out[k] = append_orthogonal_basis(
                        self.Q_out[k],
                        Vtg[:ko].T.float(),
                        k_cap=self.cfg.k_out_cap,
                    )
                    self.skill_cov_out[k].append((grads[k].T @ grads[k]) / max(grads[k].shape[0], 1))

        rec = {
            "task_id": task_id,
            "had_contrastive_fail": bool(failed_list),
            "accepted": bool(gate_rec["accepted"]),
            "setB_delta_loss": float(gate_rec["delta_loss"]),
            "q_out_rank": int(next(iter(self.Q_out.values())).shape[1]) if self.Q_out else 0,
        }
        self.round_log.append(rec)

        accepted_n = sum(1 for r in self.round_log if r["accepted"])
        if (
            self.cfg.use_cortex_geometry
            and gate_rec["accepted"]
            and self.cfg.sleep_every > 0
            and accepted_n > 0
            and accepted_n % self.cfg.sleep_every == 0
        ):
            self.sleep_consolidate()
        return rec

    def sleep_consolidate(self) -> dict[str, Any]:
        """Periodic Spectral Sleep Consolidation across coupled `o_proj + down_proj` modules."""
        if not self.cfg.use_cortex_geometry or not self.anchor_bank:
            return {"skipped": True}
        ranks_before: dict[str, int] = {}
        ranks_after: dict[str, int] = {}
        for k in self.targets:
            ranks_before[k] = int(self.Q_out[k].shape[1])
            d_out = self.Q_gen_out[k].shape[0]
            cap_out = self.cfg.k_general_shield + min(self.cfg.sleep_schema_rank, max(d_out // 2, 1))
            if self.skill_cov_out[k]:
                Q_schema, _ = compress_schema_basis_weighted(
                    self.skill_cov_out[k],
                    k_schema=min(self.cfg.sleep_schema_rank, max(d_out // 2, 1)),
                )
                self.Q_out[k] = append_orthogonal_basis(
                    self.Q_gen_out[k].clone(),
                    Q_schema.float(),
                    k_cap=cap_out,
                )
            else:
                self.Q_out[k] = self.Q_gen_out[k].clone()
            self.Q_in[k] = self.Q_gen_in[k].clone()
            ranks_after[k] = int(self.Q_out[k].shape[1])

        params = [mod.weight for mod in self.targets.values()]
        Qgi_gpu = {k: self.Q_gen_in[k].to(self.device, dtype=torch.float32) for k in self.targets}
        Qgo_gpu = {k: self.Q_gen_out[k].to(self.device, dtype=torch.float32) for k in self.targets}
        w_snap = {k: mod.weight.detach().float().clone() for k, mod in self.targets.items()}
        opt = torch.optim.Adam(params, lr=self.cfg.sleep_lr)

        def _do_sleep(_m=None):
            for _ep in range(self.cfg.sleep_epochs):
                for prompt, code in self.anchor_bank:
                    opt.zero_grad(set_to_none=True)
                    loss = -_completion_mean_logprob(
                        self.model, self.tokenizer, prompt, code, self.device, max_len=self.cfg.max_seq_len
                    )
                    loss.backward()
                    with torch.no_grad():
                        for k, mod in self.targets.items():
                            if mod.weight.grad is not None:
                                g_p = bilateral_project_grad(mod.weight.grad.float(), Qgi_gpu[k], Qgo_gpu[k])
                                mod.weight.grad.copy_(g_p.to(mod.weight.dtype))
                    opt.step()
                    with torch.no_grad():
                        for k, mod in self.targets.items():
                            dw = mod.weight.detach().float() - w_snap[k]
                            dw_p = bilateral_project_grad(dw, Qgi_gpu[k], Qgo_gpu[k])
                            mod.weight.copy_((w_snap[k] + dw_p).to(mod.weight.dtype))

        gate_rec = self.gate.evaluate_and_commit(self.model, _do_sleep, self._eval_setB_loss, label=f"sleep_{len(self.sleep_log)+1}")
        info = {
            "cycle": len(self.sleep_log) + 1,
            "n_anchors_rehearsed": len(self.anchor_bank),
            "mean_rank_before": round(float(np.mean(list(ranks_before.values()))), 1),
            "mean_rank_after": round(float(np.mean(list(ranks_after.values()))), 1),
            "accepted": bool(gate_rec["accepted"]),
            "setB_delta_loss": float(gate_rec["delta_loss"]),
        }
        self.sleep_log.append(info)
        return info
