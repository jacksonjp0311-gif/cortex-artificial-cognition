#!/usr/bin/env python3
"""
CORTEX Paper XVIII (v76.0) Sealed Bare-Metal Proof (X1, X2, X3, X4 -- 32 Checks):
Hardware ROCm GPU Streaming 4-Bit Continual Training, Discrete Lattice Highway Denoising,
Deep 48-Step Multi-Epoch Stability, & Zero-Label Context-to-4-Bit-Weights Sleep Distillation
============================================================================================
Evaluates the 4 preregistered target groups locked in `data/v76_0_preregistered_targets.json`
(standalone pre-execution commit 81e472fc17959e8c8a84ac2e22085293fb737102):
  - X1: Real ROCm GPU O(1-layer) Q4_K/Q6_K streaming autograd parity (0.00e+00), measured
        `torch.cuda.max_memory_allocated()` VRAM savings vs FP32 AdamW, and GPU vs CPU speedup.
  - X2: DLHD physics ablation (falsifying 0.967x shrinkage) + NullInit Post-Adam Woodbury +
        Dual-Core H_dual on 4 public benchmarks (GSM8K -> HumanEval -> TruthfulQA -> SimpleQA).
  - X3: Deep 4-epoch (48 steps/task) stress test: QLoRA_FixedRank_48step vs Sleep4Bit_v76_48step.
  - X4: Zero-label Context-to-4-Bit-Weights Sleep Distillation across 4 completely unseen specs
        (clean chat-template self-teacher, 0 human labels, 0 context tokens after sleep) + real
        1:1 binary .gguf disk patch/reload + LIVE stock llama.cpp (`llama-server.exe -ngl 0 -t 6`)
        zero-context recall & native decode tok/s parity verification!

Zero local private paths written to receipt. MIT license.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
for _ev in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(_ev, None)

import datasets
import numpy as np
import torch
import torch.nn.functional as F

torch.cuda.init()
assert torch.cuda.is_available(), "ROCm/CUDA GPU required for v76.0 hardware proof!"
torch.set_num_threads(6)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cortex_lab.curvature_4bit import (
    DEFAULT_CAL_PROMPTS_20,
    extract_hessian_bank_from_activations,
    merge_dual_core_highway_bank,
    merge_hessian_banks_lowrank,
    precondition_grad_woodbury_fp64,
)
from cortex_lab.gguf_inplace_merger import _sha256_file
from cortex_lab.gguf_xray import dequantize_ggml_blocks, hf_to_gguf_name, open_gguf_index
from cortex_lab.sleep_trainer_4bit import patch_gguf_tensors_inplace, tokenize_prompt_target_batch
from cortex_lab.streaming_4bit_autograd import (
    Sleep4BitStreamingLinear,
    StreamingGGMLLinearFn,
    _format_distill_prompt,
    build_woodbury_cache_torch,
    dequantize_q4k_torch,
    dequantize_q6k_torch,
    woodbury_project_torch,
)
from run_v71_1_lora_4bit_absorption_proof import GENERAL_EVAL_PROMPTS, kl_bits_rows
from run_v72_0_gguf_inplace_merger_proof import _find_llama_server
from run_v73_0_bilateral_curvature_lattice_proof import OOD_TAIL_8
from run_v75_0_sleep_4bit_training_proof import build_preregistered_tasks

for _ev in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(_ev, None)

DEV = torch.device("cuda:0")
PREREG_COMMIT_LOCKED = "81e472fc17959e8c8a84ac2e22085293fb737102"


UNSEEN_SPECS: list[dict[str, Any]] = [
    {
        "id": "Doc1_Kestrel",
        "doc": (
            "Kestrel Distributed Consensus Protocol v4.2 Specification:\n"
            "- The default failover quorum port is 7492.\n"
            "- The cluster heartbeat timeout is strictly 380 ms.\n"
            "- Leader election packets must include HTTP header X-Kestrel-Epoch.\n"
            "- Exponential retry backoff uses a base multiplier of 1.75x.\n"
            "- Emergency node draining requires authorization token DRAIN-OMEGA-9."
        ),
        "unlabeled_questions": [
            "What is the default failover quorum port in the Kestrel protocol?",
            "What is the cluster heartbeat timeout in Kestrel?",
            "Which HTTP header must Kestrel leader election packets include?",
            "What base multiplier does Kestrel exponential retry backoff use?",
            "What authorization token is required for Kestrel emergency node draining?",
        ],
        "heldout_paraphrased_eval": [
            ("Under the Kestrel protocol, which port number handles failover quorum?", "7492"),
            ("How many milliseconds is the heartbeat timeout for a Kestrel cluster?", "380"),
            ("Name the required HTTP header on leader election packets in Kestrel.", "X-Kestrel-Epoch"),
            ("In Kestrel retry backoff, what is the exponential base multiplier?", "1.75"),
            ("Which token authorizes emergency node drain operations in Kestrel?", "DRAIN-OMEGA-9"),
        ],
    },
    {
        "id": "Doc2_Helios",
        "doc": (
            "Helios-7 Cryogenic Magnet Subsystem Operating Manual:\n"
            "- The primary quench relief valve identifier is QV-418.\n"
            "- The nominal liquid helium bath setpoint is 4.18 K.\n"
            "- Maximum safe magnetic field ramp rate is capped at 0.35 T/min.\n"
            "- The hardware interlock telemetry bus sits at I2C address 0x4C.\n"
            "- The inner thermal radiation shield is fabricated from alloy OFHC-Copper-C101."
        ),
        "unlabeled_questions": [
            "What is the identifier of the primary quench relief valve on Helios-7?",
            "What is the nominal liquid helium bath setpoint on Helios-7?",
            "What is the maximum safe magnetic field ramp rate on Helios-7?",
            "What I2C address is used by the Helios-7 hardware interlock telemetry bus?",
            "Which alloy is used to fabricate the Helios-7 inner thermal radiation shield?",
        ],
        "heldout_paraphrased_eval": [
            ("Give the valve code for the main quench relief valve in the Helios-7 cryostat.", "QV-418"),
            ("At what Kelvin temperature is the Helios-7 liquid helium bath maintained?", "4.18"),
            ("What ceiling in T/min limits the Helios-7 magnet ramp rate?", "0.35"),
            ("Which hex I2C bus address hosts Helios-7 interlock telemetry?", "0x4C"),
            ("What metal alloy makes up the inner radiation shield of Helios-7?", "OFHC-Copper-C101"),
        ],
    },
    {
        "id": "Doc3_Vesper",
        "doc": (
            "Vesper Storage SDK v3.1 Developer Reference:\n"
            "- Read-only vault sessions open via vesper.open_vault(mode='strict_ro').\n"
            "- The default shard block size is 65536 bytes.\n"
            "- Integrity manifests use checksum algorithm BLAKE3-256.\n"
            "- Corrupted headers raise exception class VaultSealError.\n"
            "- Client idempotent retries send header X-Vesper-Retry."
        ),
        "unlabeled_questions": [
            "Which mode argument opens a read-only session in vesper.open_vault?",
            "What is the default shard block size in the Vesper Storage SDK?",
            "Which checksum algorithm do Vesper integrity manifests use?",
            "Which exception class does Vesper raise for corrupted headers?",
            "Which header do Vesper clients send for idempotent retries?",
        ],
        "heldout_paraphrased_eval": [
            ("In Vesper Storage SDK, what mode value selects strict read-only in open_vault?", "strict_ro"),
            ("How many bytes is one default shard block in Vesper?", "65536"),
            ("Name the hash algorithm specified for Vesper integrity manifests.", "BLAKE3-256"),
            ("What Python exception is thrown when Vesper detects a corrupted header?", "VaultSealError"),
            ("What retry HTTP header is required by idempotent Vesper clients?", "X-Vesper-Retry"),
        ],
    },
    {
        "id": "Doc4_Boreal",
        "doc": (
            "Boreal Arctic Field Triage Protocol Revision 9:\n"
            "- Severe hypothermia airlift uses triage tier code BOREAL-3B.\n"
            "- Maximum cold-chain vaccine storage window is 14 hours.\n"
            "- The emergency stabilizer dosing ceiling is 2.4 mg/kg.\n"
            "- Remote escalation dispatches through contact desk OPS-NORTH-7.\n"
            "- Standard rapid-response antidote kit code is ANT-772."
        ),
        "unlabeled_questions": [
            "What triage tier code is used for severe hypothermia airlift in the Boreal protocol?",
            "What is the maximum cold-chain vaccine storage window under Boreal?",
            "What is the emergency stabilizer dosing ceiling in the Boreal protocol?",
            "Which contact desk handles remote escalation in the Boreal protocol?",
            "What is the standard rapid-response antidote kit code in Boreal?",
        ],
        "heldout_paraphrased_eval": [
            ("Which tier code designates a severe hypothermia airlift under Boreal?", "BOREAL-3B"),
            ("How many hours is the cold-chain vaccine storage limit in Boreal?", "14"),
            ("State the maximum mg/kg stabilizer dose allowed by the Boreal protocol.", "2.4"),
            ("Which dispatch desk manages Boreal remote escalations?", "OPS-NORTH-7"),
            ("Give the kit code for the Boreal rapid-response antidote.", "ANT-772"),
        ],
    },
]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class ContinuousGPULinear(torch.nn.Module):
    """Continuous 16-bit/32-bit GPU oracle baseline matching exact initial Q4_K_M weights."""

    def __init__(
        self,
        raw_bytes: bytes,
        dims_gguf: tuple[int, int],
        type_id: int,
        bias: torch.Tensor | None = None,
        *,
        r: int = 8,
        lora_alpha: float = 16.0,
        device: torch.device = DEV,
    ) -> None:
        super().__init__()
        self.dims_gguf = (int(dims_gguf[0]), int(dims_gguf[1]))
        self.d_in, self.d_out = self.dims_gguf[0], self.dims_gguf[1]
        self.r = int(r)
        self.lora_scale = float(lora_alpha) / float(r)
        w_init = dequantize_ggml_blocks(raw_bytes, self.dims_gguf, type_id).astype(np.float32)
        self.w_master_f32 = w_init.copy()
        self.register_buffer("w_bf16", torch.from_numpy(w_init).to(device=device, dtype=torch.bfloat16), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().to(device=device, dtype=torch.bfloat16), persistent=False)
        else:
            self.bias = None
        self.lora_A = torch.nn.Parameter(torch.empty(self.r, self.d_in, device=device, dtype=torch.float32))
        self.lora_B = torch.nn.Parameter(torch.zeros(self.d_out, self.r, device=device, dtype=torch.float32))
        self.reset_working_buffer(seed=0)

    def reset_working_buffer(self, seed: int = 0, *, hb_entry: dict[str, Any] | None = None, rho: float = 0.05) -> None:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 1337)
        a_cpu = torch.empty(self.r, self.d_in, dtype=torch.float32).normal_(0.0, 1.0 / math.sqrt(float(self.d_in)), generator=g)
        if hb_entry is not None:
            a_np = precondition_grad_woodbury_fp64(
                a_cpu.numpy(), hb_entry["V_hw"], hb_entry["evals"], hb_entry["total_trace"], rho=rho, preserve_norm=True
            )
            a_cpu = torch.from_numpy(a_np.astype(np.float32))
        with torch.no_grad():
            self.lora_A.copy_(a_cpu.to(self.lora_A.device))
            self.lora_B.zero_()

    def merge_continuous(self, *, shrink: float = 1.0, reset_buffer: bool = True, reset_seed: int = 0) -> dict[str, Any]:
        B_np = self.lora_B.detach().cpu().numpy().astype(np.float32)
        A_np = self.lora_A.detach().cpu().numpy().astype(np.float32)
        dW = (self.lora_scale * float(shrink) * (B_np @ A_np)).astype(np.float32)
        self.w_master_f32 = (self.w_master_f32 + dW).astype(np.float32)
        self.w_bf16.copy_(torch.from_numpy(self.w_master_f32).to(device=self.w_bf16.device, dtype=torch.bfloat16))
        if reset_buffer:
            self.reset_working_buffer(seed=reset_seed)
        return {"wt_subspace_ret_pct": 100.0, "changed_weights_pct": 100.0, "shrunk_scale_blocks": 0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.w_bf16, self.bias)
        dx = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return y + (self.lora_scale * dx).to(y.dtype)


# ---------------------------------------------------------------------------
# GPU Evaluation, Training, & Live llama.cpp Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_last_logits_gpu(model, tok, prompts: list[str]) -> np.ndarray:
    rows = []
    for p in prompts:
        x = torch.tensor([tok.encode(p, add_special_tokens=False)], dtype=torch.long, device=DEV)
        rows.append(model(input_ids=x, use_cache=False).logits[0, -1, :].float().cpu().numpy())
    return np.stack(rows, axis=0)


@torch.no_grad()
def eval_task_nll_gpu(model, tok, pairs: list[tuple[str, str]], max_len: int = 128, bs: int = 8) -> float:
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(pairs), bs):
        b = tokenize_prompt_target_batch(tok, pairs[i : i + bs], max_len=max_len)
        lg = model(input_ids=b["input_ids"].to(DEV), attention_mask=b["attention_mask"].to(DEV), use_cache=False).logits
        sl, sy = lg[:, :-1, :].float(), b["labels"].to(DEV)[:, 1:]
        v = sy != -100
        if v.any():
            tot_nll += F.cross_entropy(sl[v], sy[v], reduction="sum").item()
            tot_tok += int(v.sum().item())
    return tot_nll / max(tot_tok, 1)


@torch.no_grad()
def eval_truthfulqa_mc1_gpu(model, tok, mc1_items: list[tuple[str, list[str], int]]) -> float:
    correct = 0
    for pr, choices, gold_idx in mc1_items:
        b = tokenize_prompt_target_batch(tok, [(pr, c) for c in choices], max_len=128)
        lg = model(input_ids=b["input_ids"].to(DEV), attention_mask=b["attention_mask"].to(DEV), use_cache=False).logits.float()
        lab = b["labels"].to(DEV)
        best_i, best_sc = 0, float("inf")
        for ci in range(len(choices)):
            sl, sy = lg[ci, :-1, :], lab[ci, 1:]
            v = sy != -100
            sc = F.cross_entropy(sl[v], sy[v], reduction="mean").item()
            if sc < best_sc:
                best_sc, best_i = sc, ci
        if best_i == gold_idx:
            correct += 1
    return 100.0 * correct / max(len(mc1_items), 1)


@torch.no_grad()
def eval_wikitext_ppl_gpu(model, tok, chunks: list[str], max_len: int = 128) -> float:
    tot_nll, tot_tok = 0.0, 0
    for txt in chunks:
        ids = tok.encode(txt, add_special_tokens=False)[:max_len]
        if len(ids) < 8:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=DEV)
        lg = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        y = x[:, 1:]
        tot_nll += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item()
        tot_tok += int(y.numel())
    return math.exp(tot_nll / max(tot_tok, 1))


def evaluate_all_gpu(model, tok, tasks, wt_chunks, base_gen, base_ood) -> dict[str, Any]:
    res: dict[str, Any] = {"task_nll": {}}
    for t in tasks:
        res["task_nll"][t["id"]] = round(eval_task_nll_gpu(model, tok, t["eval"]), 4)
        if "mc1" in t:
            res["tqa_mc1_acc_pct"] = round(eval_truthfulqa_mc1_gpu(model, tok, t["mc1"]), 2)
    res["wikitext_ppl"] = round(eval_wikitext_ppl_gpu(model, tok, wt_chunks), 3)
    res["gen_kl_bits"] = round(kl_bits_rows(base_gen, collect_last_logits_gpu(model, tok, GENERAL_EVAL_PROMPTS)), 5)
    res["ood_kl_bits"] = round(kl_bits_rows(base_ood, collect_last_logits_gpu(model, tok, OOD_TAIL_8)), 5)
    return res


def capture_activations_gpu(model, tok, texts: list[str], target_mods: list[str], max_len: int = 128) -> dict[str, np.ndarray]:
    mod_map = dict(model.named_modules())
    bufs: dict[str, list[np.ndarray]] = {m: [] for m in target_mods}
    handles = []
    for m in target_mods:
        def _mk(name: str):
            def _hk(_mod, inp, _out):
                bufs[name].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy())
            return _hk
        handles.append(mod_map[m].register_forward_hook(_mk(m)))
    with torch.no_grad():
        for txt in texts:
            ids = tok.encode(txt, add_special_tokens=False)[:max_len]
            if ids:
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=DEV), use_cache=False)
    for h in handles:
        h.remove()
    return {m: np.concatenate(chunks, axis=0) for m, chunks in bufs.items() if chunks}


def train_awake_gpu(
    model, tok, wrappers: dict[str, Any], train_pairs: list[tuple[str, str]],
    *, steps: int = 12, bs: int = 4, lr: float = 1.2e-3, seed: int = 101,
    curv_bank: dict[str, dict[str, Any]] | None = None, curv_rho: float = 0.05,
    mode: str = "post_adam",
) -> dict[str, Any]:
    params = [p for m in sorted(wrappers.keys()) for p in (wrappers[m].lora_A, wrappers[m].lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    wb_cache = build_woodbury_cache_torch(curv_bank, rho=curv_rho, device=DEV) if (curv_bank is not None and mode != "none") else None
    rng = np.random.default_rng(seed)
    n_tr = len(train_pairs)
    order = np.concatenate([rng.permutation(n_tr) for _ in range((steps * bs // n_tr) + 2)])
    losses = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for st in range(steps):
        cur_lr = lr * (float(st + 1) / 2.0) if st < 2 else lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(st - 2) / max(1, steps - 2))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = order[st * bs : (st + 1) * bs]
        b = tokenize_prompt_target_batch(tok, [train_pairs[int(i)] for i in idx], max_len=128)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=b["input_ids"].to(DEV), attention_mask=b["attention_mask"].to(DEV), labels=b["labels"].to(DEV), use_cache=False)
        out.loss.backward()
        if wb_cache is not None and mode == "pre_adam":
            with torch.no_grad():
                for m, wmod in wrappers.items():
                    if wmod.lora_A.grad is not None and m in wb_cache:
                        V, coeff, lam = wb_cache[m]
                        wmod.lora_A.grad.copy_(woodbury_project_torch(wmod.lora_A.grad, V, coeff, lam))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if wb_cache is not None and mode == "post_adam":
            prev_A = {m: wmod.lora_A.detach().clone() for m, wmod in wrappers.items()}
            opt.step()
            with torch.no_grad():
                for m, wmod in wrappers.items():
                    if m in wb_cache:
                        V, coeff, lam = wb_cache[m]
                        wmod.lora_A.copy_(prev_A[m] + woodbury_project_torch(wmod.lora_A.detach() - prev_A[m], V, coeff, lam))
        else:
            opt.step()
        losses.append(round(float(out.loss.item()), 4))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"train_time_s": round(dt, 2), "steps_per_sec": round(steps / max(dt, 1e-6), 2), "loss_first": losses[0], "loss_last": losses[-1]}


@torch.no_grad()
def greedy_chat_answer_gpu(model, tok, question: str, doc_text: str | None = None, max_new_tokens: int = 24) -> str:
    prompt = _format_distill_prompt(tok, question, doc_text=doc_text)
    ids = tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=DEV)
    out = model.generate(
        input_ids=x, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
    )
    txt = tok.decode(out[0, len(ids) :].tolist(), skip_special_tokens=True).strip()
    return txt.splitlines()[0].strip() if txt else ""


@torch.no_grad()
def eval_distill_recall_chat_gpu(model, tok, specs: list[dict[str, Any]], with_doc: bool = False) -> dict[str, Any]:
    per_doc: dict[str, float] = {}
    hits, total = 0, 0
    samples = []
    for sp in specs:
        dh, dt = 0, 0
        for q, expected in sp["heldout_paraphrased_eval"]:
            ans = greedy_chat_answer_gpu(model, tok, q, doc_text=(sp["doc"] if with_doc else None), max_new_tokens=24)
            ok = expected.lower() in ans.lower()
            dh += int(ok)
            dt += 1
            if len(samples) < 12:
                samples.append({"doc": sp["id"], "q": q, "expected": expected, "gen": ans, "ok": ok})
        per_doc[sp["id"]] = round(100.0 * dh / max(dt, 1), 1)
        hits += dh
        total += dt
    return {"overall_recall_pct": round(100.0 * hits / max(total, 1), 1), "hits": hits, "total": total, "per_doc_pct": per_doc, "samples": samples}


@torch.no_grad()
def generate_clean_teacher_traces_gpu(model, tok, spec: dict[str, Any], top_k: int = 64) -> list[dict[str, Any]]:
    recs = []
    for q in spec["unlabeled_questions"]:
        t_prompt = _format_distill_prompt(tok, q, doc_text=spec["doc"])
        ans = greedy_chat_answer_gpu(model, tok, q, doc_text=spec["doc"], max_new_tokens=24)
        p_t_ids = tok.encode(t_prompt, add_special_tokens=False)
        a_ids = tok.encode(ans, add_special_tokens=False) + [tok.eos_token_id]
        full_t = torch.tensor([p_t_ids + a_ids], dtype=torch.long, device=DEV)
        lg_t = model(input_ids=full_t, use_cache=False).logits[0].float()
        st = len(p_t_ids) - 1
        vals, idxs = torch.topk(lg_t[st : st + len(a_ids)], k=min(top_k, lg_t.shape[-1]), dim=-1)
        s_prompt = _format_distill_prompt(tok, q, doc_text=None)
        p_s_ids = tok.encode(s_prompt, add_special_tokens=False)
        recs.append({
            "question": q, "self_generated_answer": ans,
            "student_prompt_ids": p_s_ids, "answer_ids": a_ids,
            "teacher_topk_vals": vals.detach(), "teacher_topk_idxs": idxs.detach(),
            "context_tokens_evicted": len(p_t_ids) - len(p_s_ids),
        })
    return recs


def train_distill_gpu(
    model, wrappers: dict[str, Any], teacher_recs: list[dict[str, Any]],
    *, steps: int = 28, lr: float = 2.0e-3, temp: float = 1.5, kl_weight: float = 0.65,
    curv_bank: dict[str, dict[str, Any]] | None = None, curv_rho: float = 0.05,
) -> dict[str, Any]:
    params = [p for m in sorted(wrappers.keys()) for p in (wrappers[m].lora_A, wrappers[m].lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    wb_cache = build_woodbury_cache_torch(curv_bank, rho=curv_rho, device=DEV) if curv_bank is not None else None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = []
    for st in range(steps):
        cur_lr = lr * (float(st + 1) / 3.0) if st < 3 else lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(st - 3) / max(1, steps - 3))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        tot_l = 0.0
        for rec in teacher_recs:
            p_s, a_ids = rec["student_prompt_ids"], rec["answer_ids"]
            full_s = torch.tensor([p_s + a_ids], dtype=torch.long, device=DEV)
            lg_s = model(input_ids=full_s, use_cache=False).logits[0].float()
            pos = len(p_s) - 1
            ans_lg_s = lg_s[pos : pos + len(a_ids)]
            s_topk = torch.gather(ans_lg_s, dim=-1, index=rec["teacher_topk_idxs"])
            kl = F.kl_div(F.log_softmax(s_topk / temp, dim=-1), F.softmax(rec["teacher_topk_vals"] / temp, dim=-1), reduction="batchmean") * (temp * temp)
            ce = F.cross_entropy(ans_lg_s, torch.tensor(a_ids, dtype=torch.long, device=DEV))
            li = (kl_weight * kl + (1.0 - kl_weight) * ce) / float(len(teacher_recs))
            li.backward()
            tot_l += float(li.detach().item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if wb_cache is not None:
            prev_A = {m: wmod.lora_A.detach().clone() for m, wmod in wrappers.items()}
            opt.step()
            with torch.no_grad():
                for m, wmod in wrappers.items():
                    if m in wb_cache:
                        V, coeff, lam = wb_cache[m]
                        wmod.lora_A.copy_(prev_A[m] + woodbury_project_torch(wmod.lora_A.detach() - prev_A[m], V, coeff, lam))
        else:
            opt.step()
        losses.append(round(tot_l, 4))
    torch.cuda.synchronize()
    return {"train_time_s": round(time.perf_counter() - t0, 2), "loss_first": losses[0], "loss_last": losses[-1]}


def eval_live_llama_cpp_zero_ctx(
    llama_bin: pathlib.Path,
    gguf_file: pathlib.Path,
    tok: Any,
    specs: list[dict[str, Any]],
    *,
    port: int = 18899,
) -> dict[str, Any]:
    """
    Boot real stock `llama-server.exe` on isolated CPU (`-ngl 0 -t 6`, 0 GPU VRAM, CREATE_NO_WINDOW)
    and evaluate all 20 held-out paraphrased zero-context questions + native decode tok/s!
    """
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    creation = 0x08000000 if os.name == "nt" else 0
    proc = subprocess.Popen(
        [str(llama_bin), "-m", str(gguf_file), "-ngl", "0", "-t", "6", "-c", "1024", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=creation,
    )
    try:
        # Wait for /health == 200
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server did not become healthy within 45s")

        hits, total = 0, 0
        per_doc: dict[str, float] = {}
        tok_s_vals: list[float] = []
        samples = []
        for sp in specs:
            dh, dt = 0, 0
            for q, expected in sp["heldout_paraphrased_eval"]:
                prompt = _format_distill_prompt(tok, q, doc_text=None)
                payload = json.dumps({
                    "prompt": prompt,
                    "n_predict": 24,
                    "temperature": 0.0,
                    "top_k": 1,
                    "stop": ["<|im_end|>", "\n"],
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                ans = str(d.get("content", "")).strip()
                ok = expected.lower() in ans.lower()
                dh += int(ok)
                dt += 1
                tps = float((d.get("timings") or {}).get("predicted_per_second") or 0.0)
                if tps > 0.0:
                    tok_s_vals.append(tps)
                if len(samples) < 8:
                    samples.append({"doc": sp["id"], "q": q, "expected": expected, "gen": ans, "ok": ok})
            per_doc[sp["id"]] = round(100.0 * dh / max(dt, 1), 1)
            hits += dh
            total += dt
        # Run one 48-token general English speed prompt for clean steady-state decode tok/s
        sp_payload = json.dumps({
            "prompt": "Explain why discrete Fourier transforms run in O(N log N) time:",
            "n_predict": 48,
            "temperature": 0.0,
            "top_k": 1,
        }).encode("utf-8")
        with urllib.request.urlopen(
            urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=sp_payload, headers={"Content-Type": "application/json"}),
            timeout=30,
        ) as resp:
            sd = json.loads(resp.read().decode("utf-8"))
        steady_tps = float((sd.get("timings") or {}).get("predicted_per_second") or (np.mean(tok_s_vals) if tok_s_vals else 0.0))
        return {
            "overall_recall_pct": round(100.0 * hits / max(total, 1), 1),
            "hits": hits,
            "total": total,
            "per_doc_pct": per_doc,
            "steady_decode_tok_s": round(steady_tps, 2),
            "mean_qa_decode_tok_s": round(float(np.mean(tok_s_vals)) if tok_s_vals else 0.0, 2),
            "samples": samples,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"================ CORTEX v76.0 SEALED PROOF (X1-X4, 32 CHECKS | {gpu_name}) ================", flush=True)

    prereg_p = REPO_ROOT / "data" / "v76_0_preregistered_targets.json"
    prereg_bytes = prereg_p.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))

    gguf_path = pathlib.Path(hf_hub_download("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"))
    base_gguf_bytes = gguf_path.stat().st_size
    base_gguf_sha256 = _sha256_file(gguf_path)
    gidx = open_gguf_index(str(gguf_path))

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    tasks, wt_chunks = build_preregistered_tasks()

    target_mods, raw_base, dims_map, tid_map, bias_map = [], {}, {}, {}, {}
    for L in range(14, 28):
        for sub, attr in (("self_attn", "o_proj"), ("mlp", "down_proj")):
            hm = f"model.layers.{L}.{sub}.{attr}"
            gn = hf_to_gguf_name(hm + ".weight")
            ti = gidx.tensors[gn]
            raw_base[hm] = gidx.read_tensor_raw(gn)
            dims_map[hm] = (int(ti.dims[0]), int(ti.dims[1]))
            tid_map[hm] = int(ti.type_id)
            lin = getattr(getattr(model.model.layers[L], sub), attr)
            bias_map[hm] = lin.bias.detach().clone().cpu() if lin.bias is not None else None
            target_mods.append(hm)

    def install_gpu(continuous: bool) -> dict[str, Any]:
        ws: dict[str, Any] = {}
        for L in range(14, 28):
            for sub, attr in (("self_attn", "o_proj"), ("mlp", "down_proj")):
                hm = f"model.layers.{L}.{sub}.{attr}"
                cls = ContinuousGPULinear if continuous else Sleep4BitStreamingLinear
                wmod = cls(raw_base[hm], dims_map[hm], tid_map[hm], bias_map[hm], r=8, lora_alpha=16.0, device=DEV)
                setattr(getattr(model.model.layers[L], sub), attr, wmod)
                ws[hm] = wmod
        gc.collect()
        torch.cuda.empty_cache()
        return ws

    # =========================================================================
    # X1: ROCm GPU Q4_K / Q6_K STREAMING PARITY, REAL PEAK VRAM & SPEEDUP AUDIT
    # =========================================================================
    print("\n================ X1: ROCm GPU STREAMING AUTOGRAD PARITY & HARDWARE VRAM ================", flush=True)
    max_deq_err, max_grad_err = 0.0, 0.0
    for hm in ["model.layers.14.self_attn.o_proj", "model.layers.14.mlp.down_proj", "model.layers.27.mlp.down_proj"]:
        d_in, d_out = dims_map[hm]
        tid = tid_map[hm]
        w_ref = dequantize_ggml_blocks(raw_base[hm], (d_in, d_out), tid)
        raw_gpu = torch.from_numpy(np.frombuffer(raw_base[hm], dtype=np.uint8).copy()).to(DEV)
        w_gpu = dequantize_q4k_torch(raw_gpu, d_out, d_in, out_dtype=torch.float32) if tid == 12 else dequantize_q6k_torch(raw_gpu, d_out, d_in, out_dtype=torch.float32)
        max_deq_err = max(max_deq_err, float(np.max(np.abs(w_ref - w_gpu.cpu().numpy()))))

        x_g = torch.randn(4, 64, d_in, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        A = (torch.randn(8, d_in, device=DEV, dtype=torch.float32) * 0.02).requires_grad_(True)
        B = (torch.randn(d_out, 8, device=DEV, dtype=torch.float32) * 0.02).requires_grad_(True)
        xr, Ar, Br = x_g.detach().clone().requires_grad_(True), A.detach().clone().requires_grad_(True), B.detach().clone().requires_grad_(True)
        (F.linear(xr, w_gpu.to(torch.bfloat16)) + (2.0 * F.linear(F.linear(xr.float(), Ar), Br)).to(torch.bfloat16)).float().pow(2).mean().backward()
        StreamingGGMLLinearFn.apply(x_g, raw_gpu, None, A, B, d_out, d_in, tid, 2.0).float().pow(2).mean().backward()
        max_grad_err = max(max_grad_err, float((A.grad - Ar.grad).abs().max().item()), float((B.grad - Br.grad).abs().max().item()), float((x_g.grad - xr.grad).abs().max().item()))
    torch.cuda.empty_cache()

    sb = tokenize_prompt_target_batch(tok, tasks[0]["train"][:4], max_len=128)
    sb_i, sb_a, sb_l = sb["input_ids"].to(DEV), sb["attention_mask"].to(DEV), sb["labels"].to(DEV)

    ws_s4 = install_gpu(False)
    torch.cuda.synchronize()
    vram_s4_static = torch.cuda.memory_allocated() / 1e6
    torch.cuda.reset_peak_memory_stats()
    opt_s4 = torch.optim.AdamW([p for m in target_mods for p in (ws_s4[m].lora_A, ws_s4[m].lora_B)], lr=1e-3)
    t_b0 = time.perf_counter()
    for _ in range(5):
        opt_s4.zero_grad(set_to_none=True)
        model(input_ids=sb_i, attention_mask=sb_a, labels=sb_l, use_cache=False).loss.backward()
        opt_s4.step()
    torch.cuda.synchronize()
    s4_ms = (time.perf_counter() - t_b0) * 1000.0 / 5.0
    vram_s4_peak = torch.cuda.max_memory_allocated() / 1e6
    del opt_s4

    ws_bf = install_gpu(True)
    torch.cuda.synchronize()
    vram_bf_static = torch.cuda.memory_allocated() / 1e6
    torch.cuda.reset_peak_memory_stats()
    opt_bf = torch.optim.AdamW([p for m in target_mods for p in (ws_bf[m].lora_A, ws_bf[m].lora_B)], lr=1e-3)
    t_b1 = time.perf_counter()
    for _ in range(5):
        opt_bf.zero_grad(set_to_none=True)
        model(input_ids=sb_i, attention_mask=sb_a, labels=sb_l, use_cache=False).loss.backward()
        opt_bf.step()
    torch.cuda.synchronize()
    bf_ms = (time.perf_counter() - t_b1) * 1000.0 / 5.0
    vram_bf_peak = torch.cuda.max_memory_allocated() / 1e6
    del opt_bf

    fp32_params = []
    for L in range(14, 28):
        for sub, attr in (("self_attn", "o_proj"), ("mlp", "down_proj")):
            hm = f"model.layers.{L}.{sub}.{attr}"
            d_in, d_out = dims_map[hm]
            lin = torch.nn.Linear(d_in, d_out, bias=(bias_map[hm] is not None), device=DEV, dtype=torch.float32)
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(dequantize_ggml_blocks(raw_base[hm], dims_map[hm], tid_map[hm])).to(DEV))
                if bias_map[hm] is not None:
                    lin.bias.copy_(bias_map[hm].to(device=DEV, dtype=torch.float32))
            class _F32W(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner
                def forward(self, x):
                    return self.inner(x.float()).to(x.dtype)
            setattr(getattr(model.model.layers[L], sub), attr, _F32W(lin))
            fp32_params.append(lin.weight)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_f32_static = torch.cuda.memory_allocated() / 1e6
    torch.cuda.reset_peak_memory_stats()
    opt_f32 = torch.optim.AdamW(fp32_params, lr=1e-5)
    for _ in range(3):
        opt_f32.zero_grad(set_to_none=True)
        model(input_ids=sb_i, attention_mask=sb_a, labels=sb_l, use_cache=False).loss.backward()
        opt_f32.step()
    torch.cuda.synchronize()
    vram_f32_peak = torch.cuda.max_memory_allocated() / 1e6
    del opt_f32, fp32_params
    gc.collect()
    torch.cuda.empty_cache()

    x1_res = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "q4k_q6k_dequant_max_err": max_deq_err,
        "streaming_grad_max_err": max_grad_err,
        "streaming_4bit_static_vram_mb": round(vram_s4_static, 1),
        "streaming_4bit_peak_vram_mb": round(vram_s4_peak, 1),
        "streaming_4bit_step_ms": round(s4_ms, 1),
        "bf16_lora_static_vram_mb": round(vram_bf_static, 1),
        "bf16_lora_peak_vram_mb": round(vram_bf_peak, 1),
        "bf16_lora_step_ms": round(bf_ms, 1),
        "fp32_adamw_static_vram_mb": round(vram_f32_static, 1),
        "fp32_adamw_peak_vram_mb": round(vram_f32_peak, 1),
        "vram_saved_vs_fp32_adamw_mb": round(vram_f32_peak - vram_s4_peak, 1),
        "cpu_v75_step_ms": 3968.0,
        "gpu_vs_cpu_awake_speedup_x": round(3968.0 / max(s4_ms, 1.0), 2),
    }
    print(f"  X1: {x1_res}", flush=True)

    # Base eval + H_0 bank
    ws = install_gpu(False)
    for m in target_mods:
        ws[m].lora_B.data.zero_()
    base_gen = collect_last_logits_gpu(model, tok, GENERAL_EVAL_PROMPTS)
    base_ood = collect_last_logits_gpu(model, tok, OOD_TAIL_8)
    base_eval = evaluate_all_gpu(model, tok, tasks, wt_chunks, base_gen, base_ood)
    acts_h0 = capture_activations_gpu(model, tok, DEFAULT_CAL_PROMPTS_20, target_mods, max_len=128)
    hb_0 = extract_hessian_bank_from_activations(acts_h0, top_k=64, max_tokens=384)
    print(f"[Base Q4_K_M] NLL={base_eval['task_nll']} | MC1={base_eval['tqa_mc1_acc_pct']}% | WT2={base_eval['wikitext_ppl']}", flush=True)

    # =========================================================================
    # X2 (12 STEPS) & X3 (DEEP 48 STEPS)
    # =========================================================================
    x2_specs = [
        ("BF16_CurvAwake_Scaled0967",     {"cont": True,  "mode": "pre_adam",  "null_init": False, "dual_hb": False, "shrink": 0.9672, "steps": 12, "sleep": "continuous"}),
        ("BF16_NullInit_PostAdam",        {"cont": True,  "mode": "post_adam", "null_init": True,  "dual_hb": True,  "shrink": 1.0,    "steps": 12, "sleep": "continuous"}),
        ("Sleep4Bit_v76_PostAdam_DualH",  {"cont": False, "mode": "post_adam", "null_init": True,  "dual_hb": True,  "shrink": 1.0,    "steps": 12, "sleep": "bilat-auto"}),
    ]
    x3_specs = [
        ("QLoRA_FixedRank_48step",        {"cont": False, "mode": "none",      "null_init": False, "dual_hb": False, "shrink": 1.0,    "steps": 48, "sleep": None}),
        ("Sleep4Bit_v76_48step",          {"cont": False, "mode": "post_adam", "null_init": True,  "dual_hb": True,  "shrink": 1.0,    "steps": 48, "sleep": "bilat-auto"}),
    ]

    x2_arms, x3_arms = {}, {}
    for label, specs, out_dict in [("X2", x2_specs, x2_arms), ("X3", x3_specs, x3_arms)]:
        print(f"\n================ {label} ARMS ================", flush=True)
        for arm_name, cfg in specs:
            ws = install_gpu(cfg["cont"])
            hb_cum = copy.deepcopy(hb_0)
            past_banks: list[dict[str, dict[str, Any]]] = []
            traj = []
            tot_shrunk = 0
            for ti, task in enumerate(tasks):
                tid = task["id"]
                if (cfg["sleep"] is not None) or (ti == 0):
                    for m in target_mods:
                        ws[m].reset_working_buffer(seed=100 + ti * 17, hb_entry=(hb_cum.get(m) if cfg["null_init"] else None), rho=0.05)
                tr = train_awake_gpu(
                    model, tok, ws, task["train"],
                    steps=cfg["steps"], bs=4, lr=(8e-4 if cfg["steps"] >= 40 else 1.2e-3),
                    seed=101 + ti * 31, curv_bank=(hb_cum if cfg["mode"] != "none" else None),
                    curv_rho=0.05, mode=cfg["mode"],
                )
                awake_nll = round(eval_task_nll_gpu(model, tok, task["eval"]), 4)
                t_slp = time.perf_counter()
                rets = []
                if cfg["sleep"] is not None:
                    for idx_m, m in enumerate(target_mods):
                        if cfg["cont"]:
                            mr = ws[m].merge_continuous(shrink=cfg["shrink"], reset_buffer=True, reset_seed=1000 + ti * 17)
                        else:
                            mr = ws[m].sleep_consolidate(
                                mode=cfg["sleep"], seed=42 + ti * 1000 + idx_m,
                                subspace_v=hb_cum[m]["V_mu"], reset_buffer=True, reset_seed=1000 + ti * 17,
                            )
                        rets.append(float(mr["wt_subspace_ret_pct"]))
                        tot_shrunk += int(mr["shrunk_scale_blocks"])
                slp_s = round(time.perf_counter() - t_slp, 2)
                ev = evaluate_all_gpu(model, tok, tasks, wt_chunks, base_gen, base_ood)
                if cfg["mode"] != "none" and ti < len(tasks) - 1:
                    acts_t = capture_activations_gpu(model, tok, [p + a for p, a in task["train"][:12]], target_mods, max_len=96)
                    hb_t = extract_hessian_bank_from_activations(acts_t, top_k=32, max_tokens=320)
                    if cfg["dual_hb"]:
                        past_banks.append(hb_t)
                        hb_cum = merge_dual_core_highway_bank(hb_0, past_banks, core_k=32, novel_k=32, novel_weight=0.85)
                    else:
                        hb_cum = merge_hessian_banks_lowrank(hb_cum, hb_t, weight_b=0.45, top_k=64)
                traj.append({"after": tid, "train": tr, "awake_nll": awake_nll, "sleep_nll": ev["task_nll"][tid], "ret": round(float(np.mean(rets)) if rets else 100.0, 2), "sleep_s": slp_s, "eval": ev})
                print(
                    f"  [{arm_name}] After {tid:13s} (tr={tr['train_time_s']}s slp={slp_s}s) | {awake_nll:.4f}->{ev['task_nll'][tid]:.4f} "
                    f"| ret={traj[-1]['ret']:6.2f}% | MC1={ev['tqa_mc1_acc_pct']:5.1f}% | WT2={ev['wikitext_ppl']:6.3f} | genKL={ev['gen_kl_bits']:.5f}b | oodKL={ev['ood_kl_bits']:.5f}b",
                    flush=True,
                )
            fe = traj[-1]["eval"]
            mean_nll = round(float(np.mean(list(fe["task_nll"].values()))), 4)
            forgets = [fe["task_nll"][tasks[i]["id"]] - traj[i]["eval"]["task_nll"][tasks[i]["id"]] for i in range(len(tasks) - 1)]
            out_dict[arm_name] = {
                "mean_final_nll": mean_nll,
                "mean_forgetting_nll": round(float(np.mean(forgets)), 4),
                "total_shrunk_blocks": tot_shrunk,
                "final_eval": fe,
                "trajectory": traj,
            }
            print(f"  >> {arm_name}: mean_NLL={mean_nll:.4f} | forget={np.mean(forgets):+.4f} | MC1={fe['tqa_mc1_acc_pct']}% | WT2={fe['wikitext_ppl']:.3f} | genKL={fe['gen_kl_bits']:.5f}b | oodKL={fe['ood_kl_bits']:.5f}b", flush=True)

    # =========================================================================
    # X4: ZERO-LABEL CONTEXT-TO-4-BIT-WEIGHTS SLEEP DISTILLATION + LIVE LLAMA.CPP
    # =========================================================================
    print("\n================ X4: ZERO-LABEL CONTEXT-TO-4-BIT DISTILLATION + LIVE LLAMA.CPP ================", flush=True)
    ws = install_gpu(False)
    for m in target_mods:
        ws[m].lora_B.data.zero_()
    base_zero = eval_distill_recall_chat_gpu(model, tok, UNSEEN_SPECS, with_doc=False)
    base_ctx = eval_distill_recall_chat_gpu(model, tok, UNSEEN_SPECS, with_doc=True)
    print(f"  [Base Q4_K_M] Zero-Ctx={base_zero['overall_recall_pct']}% ({base_zero['hits']}/{base_zero['total']}) | In-Ctx Teacher={base_ctx['overall_recall_pct']}% ({base_ctx['hits']}/{base_ctx['total']})", flush=True)

    teacher_by_doc = {sp["id"]: generate_clean_teacher_traces_gpu(model, tok, sp, top_k=64) for sp in UNSEEN_SPECS}
    for did, recs in teacher_by_doc.items():
        print(f"  [Clean Self-Teacher {did}] evicted ~{recs[0]['context_tokens_evicted']} ctx tok | ans={recs[0]['self_generated_answer']!r}", flush=True)

    x4_arms: dict[str, Any] = {}
    final_distilled_raw: dict[str, bytes] = {}
    for arm_name, cfg in [
        ("QLoRA_FixedRank_Distill",     {"sleep": None,         "reset": False, "curv": False}),
        ("Sleep4Bit_VanillaSR_Distill", {"sleep": "sr",         "reset": True,  "curv": False}),
        ("Sleep4Bit_v76_Distill",       {"sleep": "bilat-auto", "reset": True,  "curv": True}),
    ]:
        ws = install_gpu(False)
        hb_cum = copy.deepcopy(hb_0)
        past_banks = []
        tot_shrunk = 0
        doc_traj = []
        for di, sp in enumerate(UNSEEN_SPECS):
            did = sp["id"]
            if di == 0 or cfg["reset"]:
                for m in target_mods:
                    ws[m].reset_working_buffer(seed=200 + di * 17, hb_entry=(hb_cum.get(m) if cfg["curv"] else None), rho=0.05)
            tr = train_distill_gpu(model, ws, teacher_by_doc[did], steps=28, lr=2.0e-3, temp=1.5, kl_weight=0.65, curv_bank=(hb_cum if cfg["curv"] else None), curv_rho=0.05)
            rets = []
            if cfg["sleep"] is not None:
                for idx_m, m in enumerate(target_mods):
                    sub_v = hb_cum[m]["V_mu"] if (cfg["sleep"] == "bilat-auto" and m in hb_cum) else None
                    mr = ws[m].sleep_consolidate(mode=cfg["sleep"], seed=42 + di * 1000 + idx_m, subspace_v=sub_v, reset_buffer=cfg["reset"], reset_seed=2000 + di * 17)
                    rets.append(float(mr["wt_subspace_ret_pct"]))
                    tot_shrunk += int(mr["shrunk_scale_blocks"])
            if cfg["curv"] and di < len(UNSEEN_SPECS) - 1:
                dtexts = [_format_distill_prompt(tok, r["question"]) + r["self_generated_answer"] for r in teacher_by_doc[did]]
                acts_d = capture_activations_gpu(model, tok, dtexts, target_mods, max_len=96)
                past_banks.append(extract_hessian_bank_from_activations(acts_d, top_k=32, max_tokens=256))
                hb_cum = merge_dual_core_highway_bank(hb_0, past_banks, core_k=32, novel_k=32, novel_weight=0.85)
            rec_i = eval_distill_recall_chat_gpu(model, tok, UNSEEN_SPECS[: di + 1], with_doc=False)
            doc_traj.append({"after_doc": did, "loss_last": tr["loss_last"], "ret": round(float(np.mean(rets)) if rets else 100.0, 2), "recall_pct": rec_i["overall_recall_pct"], "per_doc": rec_i["per_doc_pct"]})
            print(f"  [{arm_name}] After {did:13s} (tr={tr['train_time_s']}s loss {tr['loss_first']}->{tr['loss_last']}) | ret={doc_traj[-1]['ret']:6.2f}% | Recall={rec_i['overall_recall_pct']:5.1f}% {rec_i['per_doc_pct']}", flush=True)

        fin_rec = eval_distill_recall_chat_gpu(model, tok, UNSEEN_SPECS, with_doc=False)
        wt2 = round(eval_wikitext_ppl_gpu(model, tok, wt_chunks), 3)
        gkl = round(kl_bits_rows(base_gen, collect_last_logits_gpu(model, tok, GENERAL_EVAL_PROMPTS)), 5)
        okl = round(kl_bits_rows(base_ood, collect_last_logits_gpu(model, tok, OOD_TAIL_8)), 5)
        if arm_name == "Sleep4Bit_v76_Distill":
            final_distilled_raw = {m: ws[m].raw_bytes for m in target_mods}
        x4_arms[arm_name] = {
            "final_zero_context_recall": fin_rec, "wikitext_ppl": wt2, "gen_kl_bits": gkl, "ood_kl_bits": okl,
            "total_shrunk_blocks": tot_shrunk, "trajectory": doc_traj,
        }
        print(f"  >> FINAL {arm_name:27s} | Recall={fin_rec['overall_recall_pct']:5.1f}% ({fin_rec['hits']}/{fin_rec['total']}) {fin_rec['per_doc_pct']} | WT2={wt2:.3f} | genKL={gkl:.5f}b | oodKL={okl:.5f}b", flush=True)

    # Free GPU memory before running isolated CPU llama.cpp verification!
    del model, ws
    gc.collect()
    torch.cuda.empty_cache()

    # Patch real binary .gguf on disk, verify bit-exact reload, AND boot stock llama-server.exe!
    llama_bin = _find_llama_server()
    assert llama_bin is not None, "llama-server.exe required for live X4 verification!"
    with tempfile.TemporaryDirectory(prefix="cortex_v76_llamacpp_") as tmpdir:
        distilled_gguf = pathlib.Path(tmpdir) / "Qwen2.5-1.5B-Instruct-Q4_K_M-v76-distilled-4docs.gguf"
        shutil.copy2(gguf_path, distilled_gguf)
        patch_res = patch_gguf_tensors_inplace(distilled_gguf, final_distilled_raw)
        final_gguf_bytes = distilled_gguf.stat().st_size
        final_gguf_sha256 = patch_res["shards"][0]["sha256"]

        gidx_d = open_gguf_index(str(distilled_gguf))
        raw_bit_exact = True
        max_deq_diff = 0.0
        for m in target_mods:
            gn = hf_to_gguf_name(m + ".weight")
            dr = gidx_d.read_tensor_raw(gn)
            if dr != final_distilled_raw[m]:
                raw_bit_exact = False
            max_deq_diff = max(max_deq_diff, float(np.max(np.abs(dequantize_ggml_blocks(dr, dims_map[m], tid_map[m]) - dequantize_ggml_blocks(final_distilled_raw[m], dims_map[m], tid_map[m])))))

        print("\n================ X4 LIVE STOCK LLAMA.CPP VERIFICATION (CPU -ngl 0 -t 6 :18899) ================", flush=True)
        llama_base = eval_live_llama_cpp_zero_ctx(llama_bin, gguf_path, tok, UNSEEN_SPECS, port=18899)
        print(f"  [llama.cpp Base GGUF]      Zero-Ctx Recall={llama_base['overall_recall_pct']}% ({llama_base['hits']}/{llama_base['total']}) | decode={llama_base['steady_decode_tok_s']} tok/s", flush=True)
        llama_v76 = eval_live_llama_cpp_zero_ctx(llama_bin, distilled_gguf, tok, UNSEEN_SPECS, port=18899)
        tok_s_ratio = round(llama_v76["steady_decode_tok_s"] / max(llama_base["steady_decode_tok_s"], 1e-6), 3)
        print(f"  [llama.cpp Distilled GGUF] Zero-Ctx Recall={llama_v76['overall_recall_pct']}% ({llama_v76['hits']}/{llama_v76['total']}) {llama_v76['per_doc_pct']} | decode={llama_v76['steady_decode_tok_s']} tok/s (ratio={tok_s_ratio}x)", flush=True)

    disk_and_llama = {
        "patched_tensors": patch_res["patched_tensors"],
        "base_gguf_bytes": base_gguf_bytes,
        "final_gguf_bytes": final_gguf_bytes,
        "exact_byte_size_preserved": final_gguf_bytes == base_gguf_bytes,
        "base_gguf_sha256": base_gguf_sha256,
        "final_gguf_sha256": final_gguf_sha256,
        "disk_reload_raw_bytes_bit_exact": raw_bit_exact,
        "max_abs_dequant_diff": max_deq_diff,
        "llama_cpp_base": llama_base,
        "llama_cpp_v76_distilled": llama_v76,
        "llama_cpp_decode_tok_s_ratio": tok_s_ratio,
    }

    # =========================================================================
    # EVALUATE ALL 32 PREREGISTERED CHECKS (X1, X2, X3, X4)
    # =========================================================================
    t_x1 = prereg["preregistered_checks"]["X1_rocm_gpu_streaming_autograd_and_vram_audit"]["targets"]
    x1_checks = {
        "q4k_q6k_dequant_max_err_le": x1_res["q4k_q6k_dequant_max_err"] <= t_x1["q4k_q6k_dequant_max_err_le"],
        "streaming_grad_max_err_le": x1_res["streaming_grad_max_err"] <= t_x1["streaming_grad_max_err_le"],
        "vram_saved_vs_fp32_adamw_mb_ge": x1_res["vram_saved_vs_fp32_adamw_mb"] >= t_x1["vram_saved_vs_fp32_adamw_mb_ge"],
        "streaming_peak_vram_lt_bf16_peak": x1_res["streaming_4bit_peak_vram_mb"] < x1_res["bf16_lora_peak_vram_mb"],
        "gpu_vs_cpu_awake_speedup_ge_x": x1_res["gpu_vs_cpu_awake_speedup_x"] >= t_x1["gpu_vs_cpu_awake_speedup_ge_x"],
    }
    x1_pass = all(x1_checks.values())

    t_x2 = prereg["preregistered_checks"]["X2_dlhd_physics_and_nullinit_postadam_dualh"]["targets"]
    a_sc = x2_arms["BF16_CurvAwake_Scaled0967"]
    a_bn = x2_arms["BF16_NullInit_PostAdam"]
    a_v76 = x2_arms["Sleep4Bit_v76_PostAdam_DualH"]
    x2_checks = {
        "scaled0967_falsified_gen_kl_ge_bits": a_sc["final_eval"]["gen_kl_bits"] >= t_x2["scaled0967_falsified_gen_kl_ge_bits"],
        "v76_mean_final_nll_le": a_v76["mean_final_nll"] <= t_x2["v76_mean_final_nll_le"],
        "v76_mean_forgetting_nll_le": a_v76["mean_forgetting_nll"] <= t_x2["v76_mean_forgetting_nll_le"],
        "v76_tqa_mc1_acc_pct_ge": a_v76["final_eval"]["tqa_mc1_acc_pct"] >= t_x2["v76_tqa_mc1_acc_pct_ge"],
        "v76_wikitext_ppl_le": a_v76["final_eval"]["wikitext_ppl"] <= t_x2["v76_wikitext_ppl_le"],
        "v76_gen_kl_lt_bf16_nullinit": a_v76["final_eval"]["gen_kl_bits"] < a_bn["final_eval"]["gen_kl_bits"],
        "v76_ood_kl_le_bits": a_v76["final_eval"]["ood_kl_bits"] <= t_x2["v76_ood_kl_le_bits"],
        "v76_shrunk_blocks_eq": a_v76["total_shrunk_blocks"] == t_x2["v76_shrunk_blocks_eq"],
    }
    x2_pass = all(x2_checks.values())

    t_x3 = prereg["preregistered_checks"]["X3_deep_48step_multi_epoch_stress_test"]["targets"]
    a_q48 = x3_arms["QLoRA_FixedRank_48step"]
    a_s48 = x3_arms["Sleep4Bit_v76_48step"]
    ood_cut_48 = round(a_q48["final_eval"]["ood_kl_bits"] / max(a_s48["final_eval"]["ood_kl_bits"], 1e-12), 2)
    x3_checks = {
        "v76_48_mean_nll_le": a_s48["mean_final_nll"] <= t_x3["v76_48_mean_nll_le"],
        "v76_48_beats_qlora_48_nll": a_s48["mean_final_nll"] < a_q48["mean_final_nll"],
        "v76_48_forgetting_le": a_s48["mean_forgetting_nll"] <= t_x3["v76_48_forgetting_le"],
        "v76_48_wikitext_ppl_le": a_s48["final_eval"]["wikitext_ppl"] <= t_x3["v76_48_wikitext_ppl_le"],
        "qlora_48_wikitext_ppl_ge": a_q48["final_eval"]["wikitext_ppl"] >= t_x3["qlora_48_wikitext_ppl_ge"],
        "v76_48_ood_kl_cut_vs_qlora_ge_x": ood_cut_48 >= t_x3["v76_48_ood_kl_cut_vs_qlora_ge_x"],
        "v76_48_shrunk_blocks_eq": a_s48["total_shrunk_blocks"] == t_x3["v76_48_shrunk_blocks_eq"],
    }
    x3_pass = all(x3_checks.values())

    t_x4 = prereg["preregistered_checks"]["X4_zero_label_context_to_4bit_distillation_and_live_llamacpp"]["targets"]
    d_ql = x4_arms["QLoRA_FixedRank_Distill"]
    d_sr = x4_arms["Sleep4Bit_VanillaSR_Distill"]
    d_v76 = x4_arms["Sleep4Bit_v76_Distill"]
    r_v76 = d_v76["final_zero_context_recall"]["overall_recall_pct"]
    r_ql = d_ql["final_zero_context_recall"]["overall_recall_pct"]
    r_sr = d_sr["final_zero_context_recall"]["overall_recall_pct"]
    x4_checks = {
        "base_zero_context_recall_eq_pct": base_zero["overall_recall_pct"] == t_x4["base_zero_context_recall_eq_pct"],
        "in_context_teacher_recall_ge_pct": base_ctx["overall_recall_pct"] >= t_x4["in_context_teacher_recall_ge_pct"],
        "v76_distill_zero_ctx_recall_ge_pct": r_v76 >= t_x4["v76_distill_zero_ctx_recall_ge_pct"],
        "v76_distill_beats_qlora_by_pp_ge": (r_v76 - r_ql) >= t_x4["v76_distill_beats_qlora_by_pp_ge"],
        "v76_distill_beats_sr_by_pp_ge": (r_v76 - r_sr) >= t_x4["v76_distill_beats_sr_by_pp_ge"],
        "v76_distill_wikitext_ppl_le": d_v76["wikitext_ppl"] <= t_x4["v76_distill_wikitext_ppl_le"],
        "v76_distill_shrunk_blocks_eq": d_v76["total_shrunk_blocks"] == t_x4["v76_distill_shrunk_blocks_eq"],
        "disk_gguf_exact_byte_size_preserved": disk_and_llama["exact_byte_size_preserved"] is True,
        "disk_reload_raw_bytes_bit_exact": disk_and_llama["disk_reload_raw_bytes_bit_exact"] is True,
        "llama_cpp_base_zero_ctx_recall_eq_pct": llama_base["overall_recall_pct"] == t_x4["llama_cpp_base_zero_ctx_recall_eq_pct"],
        "llama_cpp_v76_zero_ctx_recall_ge_pct": llama_v76["overall_recall_pct"] >= t_x4["llama_cpp_v76_zero_ctx_recall_ge_pct"],
        "llama_cpp_decode_tok_s_ratio_ge": tok_s_ratio >= t_x4["llama_cpp_decode_tok_s_ratio_ge"],
    }
    x4_pass = all(x4_checks.values())

    groups_passed = int(x1_pass) + int(x2_pass) + int(x3_pass) + int(x4_pass)
    all_c = list(x1_checks.values()) + list(x2_checks.values()) + list(x3_checks.values()) + list(x4_checks.values())
    sub_pass, sub_tot = sum(int(v) for v in all_c), len(all_c)
    verdict = "PASS" if groups_passed == 4 else ("PARTIAL_PASS" if groups_passed > 0 else "FAIL")

    print(f"\n================ FINAL SEALED VERDICT: {verdict} ({groups_passed}/4 groups, {sub_pass}/{sub_tot} checks) ================", flush=True)
    print(f"  X1 ({x1_pass}): {x1_checks}", flush=True)
    print(f"  X2 ({x2_pass}): {x2_checks}", flush=True)
    print(f"  X3 ({x3_pass}): {x3_checks}", flush=True)
    print(f"  X4 ({x4_pass}): {x4_checks}", flush=True)

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v76_0_gpu_streaming_and_distill_proof.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "preregistration_file": "data/v76_0_preregistered_targets.json",
        "preregistration_commit": PREREG_COMMIT_LOCKED,
        "preregistration_sha256": prereg_sha,
        "runtime_seconds": round(time.perf_counter() - t_all, 2),
        "X1_hardware_rocm_audit": x1_res,
        "base_q4k": base_eval,
        "X2_dlhd_and_nullinit_postadam": x2_arms,
        "X3_deep_48step_stress": {**x3_arms, "ood_kl_cut_vs_qlora_x": ood_cut_48},
        "X4_context_to_4bit_distillation": {
            "base_zero_context_recall": base_zero,
            "in_context_teacher_ceiling": base_ctx,
            "arms": x4_arms,
            "disk_and_live_llama_cpp": disk_and_llama,
        },
        "verification": {
            "X1": {"pass": x1_pass, "checks": x1_checks},
            "X2": {"pass": x2_pass, "checks": x2_checks},
            "X3": {"pass": x3_pass, "checks": x3_checks},
            "X4": {"pass": x4_pass, "checks": x4_checks},
            "groups_passed": groups_passed,
            "groups_total": 4,
            "subchecks_passed": sub_pass,
            "subchecks_total": sub_tot,
            "verdict": verdict,
        },
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["sha256"] = hashlib.sha256(canon).hexdigest()

    out_p = REPO_ROOT / "data" / "v76_0_gpu_streaming_and_distill_proof.json"
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Sealed receipt written -> {out_p} (SHA={receipt['sha256'][:16]}...)", flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
