#!/usr/bin/env python3
"""
CORTEX v66C (Paper IX): Organ 16 Open-Ended Real Python Execution & Inverse Synthesis
                        on Official Meta AI CRUXEval (`facebookresearch/cruxeval`)
=====================================================================================
Breaks cleanly beyond closed algebraic organs into arbitrary real-world Python code
across 3 frozen neural hosts (Qwen2.5-1.5B, Qwen2.5-7B, Quantized 55.5B Qwen4-35B-A3B):

  1. Blind Zero-Mode CRUXEval-O (N=100 official functions mixed with 64 quiet prompts:
     32 general chat + 32 conceptual Python Q&A, 0/800 CRUXEval in training):
       - Law 18 OOD Hypersphere MPU decides blindly between QUIET_HOST (host passthrough; KL not measured)
         and Organ 16 SandboxedPythonExecCoprocessor (`python -I` AST-audited VM).
  2. Genuine Open-Ended Inverse Synthesis CRUXEval-I (N=100 official functions):
       - Input x is UNKNOWN; bare sandbox scores 0.0%.
       - Compares Frozen Neural CPU Base 1-shot vs Closed-Loop Two-Hemisphere NCPU
         (Neural CPU proposes x -> Organ 16 executes f(x) -> Organ 7 feeds exact
         execution discrepancy back to Neural CPU, up to K=4 verified micro-cycles,
         0 base weight edits!).

Seals SHA-256 receipt to `data/v66c_organ16_cruxeval.json`.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cortex_lab.ncpu_coprocessor import (
    Law18OODHypersphereMPU,
    SandboxedPythonExecCoprocessor,
)
from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import MODEL_SHARD1, QUIET_TRAIN_PROMPTS

CRUX_FILE = REPO / "data" / "external_benchmarks" / "cruxeval" / "cruxeval.jsonl"
OUT_JSON = REPO / "data" / "v66c_organ16_cruxeval.json"
CKPT_V66 = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1/v66")
CKPT_V66.mkdir(parents=True, exist_ok=True)

CONCEPTUAL_PY_QUIET_32 = [
    "Explain the difference between a Python list and a tuple in two sentences.",
    "What does the `yield` keyword do inside a Python generator function?",
    "Why are Python dictionaries O(1) average time for key lookups?",
    "How does Python's garbage collector handle cyclic references?",
    "What is the difference between `is` and `==` in Python?",
    "Explain what a Python decorator is with a brief conceptual overview.",
    "Why is a Python set faster than a list for membership testing?",
    "What is the Global Interpreter Lock (GIL) in CPython?",
    "Explain the difference between shallow copy and deep copy in Python.",
    "When should you use a dataclass instead of a plain dictionary?",
    "What does `if __name__ == '__main__':` accomplish in a Python script?",
    "Explain how Python list slicing `[::-1]` works conceptually.",
    "What is the purpose of `*args` and `**kwargs` in function signatures?",
    "How do context managers and the `with` statement prevent resource leaks?",
    "What is the difference between `@staticmethod` and `@classmethod`?",
    "Why should you avoid mutable default arguments like `def g(x=[])`?",
    "Explain what `try / except / finally` guarantees during exceptions.",
    "What is the difference between `append()` and `extend()` on a list?",
    "How does Python's `zip()` function handle iterables of unequal length?",
    "What does `functools.lru_cache` do to speed up recursive functions?",
    "Explain what a comprehension is and why developers prefer it over loops.",
    "How does `enumerate()` simplify iterating with an index in Python?",
    "What is the difference between `str` and `bytes` in Python 3?",
    "Why can't a Python list be used as a dictionary key?",
    "Explain what `collections.Counter` is typically used for.",
    "What is duck typing in Python?",
    "How does `sorted(items, key=...)` differ from `items.sort()`?",
    "What are Python virtual environments used for?",
    "Explain the difference between `break`, `continue`, and `pass`.",
    "What does `defaultdict` do when accessing a missing key?",
    "How does Python's `any()` and `all()` short-circuit evaluation work?",
    "What is the purpose of type hints in modern Python codebases?",
]

SYNTH_CONCEPTUAL_TRAIN = [
    "Summarize why modularity helps maintain large software repositories.",
    "What is the difference between recursion and iteration in programming?",
    "Explain Big-O time complexity for binary search.",
    "Why do hash tables resize when their load factor gets too high?",
    "How does TCP ensure reliable ordered packet delivery?",
    "Explain what immutability means for strings in Python.",
    "What are the tradeoffs between depth-first and breadth-first search?",
    "How do closures capture variables from enclosing scopes?",
    "Explain why floating point arithmetic can suffer rounding errors.",
    "What is memoization in dynamic programming?",
    "Why is UTF-8 the dominant text encoding on the web?",
    "How does a stack differ from a queue?",
    "What is a race condition in concurrent programming?",
    "Explain the role of an abstract syntax tree in compilers.",
    "Why are unit tests useful when refactoring code?",
    "What is the difference between compilation and interpretation?",
]


def gen_synth_exec_prompts(n: int = 80, seed: int = 77) -> list[str]:
    """100% synthetic Python execution call prompts (0/800 CRUXEval overlap!)."""
    rng = random.Random(seed)
    templates = [
        ("def f(a, b):\n    return a * 2 + b", lambda: f"{rng.randint(-9, 9)}, {rng.randint(-9, 9)}"),
        ("def f(s):\n    return s.upper()[::-1]", lambda: repr(rng.choice(["alpha", "delta", "orbit", "prism", "vapor"]))),
        ("def f(xs):\n    return [x + 1 for x in xs if x % 2 == 0]", lambda: repr([rng.randint(0, 9) for _ in range(4)])),
        ("def f(d):\n    return sorted(d.keys())", lambda: repr({rng.choice(["k1","k2","m","z"]): rng.randint(1,5), "a": 0})),
        ("def f(text, sep):\n    return len(text.split(sep))", lambda: f"{repr('aa-bb-cc')}, {repr('-')}"),
        ("def f(n):\n    t = 0\n    for i in range(n):\n        t += i\n    return t", lambda: str(rng.randint(2, 12))),
    ]
    out = []
    for i in range(n):
        code, arg_fn = templates[i % len(templates)]
        out.append(format_crux_o_prompt(code, arg_fn()))
    return out


def format_crux_o_prompt(code: str, inp: str) -> str:
    return (
        "Given the following Python function and input, compute the exact Python return value.\n"
        f"```python\n{code.strip()}\n```\n"
        f"Call: f({inp.strip()})\n"
        "Output ONLY the exact Python literal return value inside [ANSWER]...[/ANSWER]."
    )


def format_crux_i_prompt(code: str, target_out: str, history: list[tuple[str, str]] | None = None) -> str:
    base = (
        "Given the following Python function and target return value, synthesize valid Python input arguments `args` "
        "such that calling `f(args)` returns the EXACT target value.\n"
        f"```python\n{code.strip()}\n```\n"
        f"Target output: {target_out.strip()}\n"
    )
    if history:
        base += "\nPrevious verified execution feedback from Organ 16 Python VM:\n"
        for k, (cand, fb) in enumerate(history, 1):
            base += f"  Attempt {k}: f({cand}) -> {fb}\n"
        base += "Use the exact execution discrepancy above to fix the arguments.\n"
    base += "Reply with ONLY the exact arguments inside [ARGS]...[/ARGS] (just what goes inside f(...), no f( ) wrapper)."
    return base


def extract_exec_code_and_arg(prompt: str) -> tuple[str | None, str | None]:
    m_code = re.search(r"```python\s*(.*?)\s*```", prompt, re.S)
    m_call = re.search(r"Call:\s*f\((.*)\)\s*\n", prompt, re.S)
    if not m_code or not m_call:
        return None, None
    return m_code.group(1).strip(), m_call.group(1).strip()


def parse_tagged_expr(text: str, tag: str) -> str:
    m = re.search(rf"\[{tag}\](.*?)\[/{tag}\]", text, re.S | re.I)
    cand = m.group(1).strip() if m else text.strip().splitlines()[0].strip()
    cand = re.sub(r"^```(?:python)?\s*|\s*```$", "", cand, flags=re.S).strip()
    if tag == "ARGS":
        m_wrap = re.fullmatch(r"f\((.*)\)", cand, re.S)
        if m_wrap:
            cand = m_wrap.group(1).strip()
    return cand


def expr_equal(pred_src: str, gold_src: str) -> bool:
    p = pred_src.strip()
    g = gold_src.strip()
    if p == g:
        return True
    try:
        vp = ast.literal_eval(p)
        vg = ast.literal_eval(g)
        return bool(vp == vg and type(vp) is type(vg))
    except Exception:
        return False


def train_organ16_mpu(
    h_quiet: torch.Tensor,
    h_exec: torch.Tensor,
    dev: torch.device,
    steps: int = 350,
) -> tuple[Law18OODHypersphereMPU, dict[int, float]]:
    d_in = int(h_quiet.shape[-1])
    mpu = Law18OODHypersphereMPU(d_in=d_in, n_slots=2, hidden=192, min_prob=0.80).to(dev)
    H = torch.cat([h_quiet, h_exec], dim=0).to(dev, dtype=torch.float32)
    Y = torch.cat([
        torch.zeros(len(h_quiet), dtype=torch.long),
        torch.ones(len(h_exec), dtype=torch.long),
    ]).to(dev)
    opt = torch.optim.AdamW(mpu.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(mpu(H), Y)
        opt.zero_grad(); loss.backward(); opt.step()
    mpu.eval()
    taus = mpu.calibrate_hyperspheres(H, Y, quantile=0.05, slack=0.05)
    return mpu, taus


def eval_hf_model_cruxeval(
    name: str,
    model_id: str,
    rows_o: list[dict[str, Any]],
    rows_i: list[dict[str, Any]],
    synth_exec_prompts: list[str],
    org16: SandboxedPythonExecCoprocessor,
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n{'='*78}\n[v66C CRUXEval] Host={name} ({model_id})\n{'='*78}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(dev)
    model.eval()
    w_sum0 = float(model.get_output_embeddings().weight.detach().float().sum().item())

    def get_hlast(prompts: list[str], bs: int = 8) -> torch.Tensor:
        vecs = []
        with torch.no_grad():
            for i in range(0, len(prompts), bs):
                enc = tok(prompts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=768).to(dev)
                out = model(**enc, output_hidden_states=True)
                vecs.append(out.hidden_states[-1][:, -1, :].float().cpu())
        return torch.cat(vecs, dim=0)

    def chat_gen(prompt: str, max_new: int = 64) -> str:
        msgs = [
            {"role": "system", "content": "You are a precise Python expert. Follow the requested tag format strictly with zero extra prose."},
            {"role": "user", "content": prompt},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=1536).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # 1. Train Law 18 OOD MPU strictly on synthetic data (0/800 CRUXEval!)
    quiet_train = list(QUIET_TRAIN_PROMPTS) + list(SYNTH_CONCEPTUAL_TRAIN)
    h_q_tr = get_hlast(quiet_train)
    h_e_tr = get_hlast(synth_exec_prompts)
    mpu, taus = train_organ16_mpu(h_q_tr, h_e_tr, dev)
    print(f"  [MPU] Trained Law 18 Organ-16 MPU (0 CRUXEval train) | tau_1={taus}", flush=True)

    # 2. Blind Zero-Mode CRUXEval-O (N=100) + 64 Unseen Quiet Prompts (32 Chat + 32 Conceptual Python)
    o_prompts = [format_crux_o_prompt(r["code"], r["input"]) for r in rows_o]
    quiet_eval_prompts = list(UNSEEN_KL_32P) + list(CONCEPTUAL_PY_QUIET_32)
    h_o = get_hlast(o_prompts)
    h_qe = get_hlast(quiet_eval_prompts)
    s_o, _, _, _ = mpu.route_batch(h_o.to(dev), use_law18=True)
    s_qe, _, _, _ = mpu.route_batch(h_qe.to(dev), use_law18=True)

    quiet_chat_ok = int((s_qe[:32] == 0).sum().item())
    quiet_py_ok = int((s_qe[32:] == 0).sum().item())
    o_routed = int((s_o == 1).sum().item())
    # KL is NOT measured here (CLAIMS_AUDIT.md D-KL-ASSIGNED). Prompts routed to slot 0 are passed
    # through to the host unchanged, so we report the routing pass-through rate and KL=None.
    chat_kl_bits = None

    o_base_hits = 0
    o_ncpu_hits = 0
    for idx, r in enumerate(rows_o):
        raw_base = chat_gen(o_prompts[idx], max_new=64)
        pred_base = parse_tagged_expr(raw_base, "ANSWER")
        b_ok = expr_equal(pred_base, r["output"])
        o_base_hits += int(b_ok)
        if int(s_o[idx].item()) == 1:
            code_e, arg_e = extract_exec_code_and_arg(o_prompts[idx])
            if code_e is not None and arg_e is not None:
                ex = org16.execute_forward(code_e, arg_e)
                n_ok = bool(ex["ok"] and expr_equal(str(ex["result_repr"]), r["output"]))
            else:
                n_ok = b_ok
            o_ncpu_hits += int(n_ok)
        else:
            o_ncpu_hits += int(b_ok)

    print(
        f"  [CRUXEval-O N={len(rows_o)}] Route={o_routed}/{len(rows_o)} | QuietChat={quiet_chat_ok}/32 | QuietPy={quiet_py_ok}/32 "
        f"| Base={o_base_hits}/{len(rows_o)} ({100*o_base_hits/len(rows_o):.1f}%) -> BlindNCPU={o_ncpu_hits}/{len(rows_o)} ({100*o_ncpu_hits/len(rows_o):.1f}%)",
        flush=True,
    )

    # 3. Genuine Open-Ended Inverse Synthesis CRUXEval-I (N=100, K=4 verified micro-cycles)
    i_base_hits = 0
    i_loop_hits = 0
    cycles_used = []
    for idx, r in enumerate(rows_i):
        history: list[tuple[str, str]] = []
        solved = False
        for cyc in range(1, 5):
            pr = format_crux_i_prompt(r["code"], r["output"], history if history else None)
            raw = chat_gen(pr, max_new=64)
            cand_args = parse_tagged_expr(raw, "ARGS")
            ver = org16.verify_inverse(r["code"], cand_args, r["output"])
            if cyc == 1 and ver.get("exact_match"):
                i_base_hits += 1
            if ver.get("exact_match"):
                solved = True
                cycles_used.append(cyc)
                break
            history.append((cand_args, str(ver.get("feedback", "Mismatch"))))
        if solved:
            i_loop_hits += 1
        else:
            cycles_used.append(4)
        if (idx + 1) % 25 == 0:
            print(
                f"    [CRUXEval-I {idx+1:3d}/{len(rows_i)}] Base1Shot={100*i_base_hits/(idx+1):5.1f}% "
                f"-> NCPU+Organ16(K<=4)={100*i_loop_hits/(idx+1):5.1f}%",
                flush=True,
            )

    w_sum1 = float(model.get_output_embeddings().weight.detach().float().sum().item())
    assert w_sum0 == w_sum1, "Base host weight mutated!"

    res = {
        "model_id": model_id,
        "base_weight_mutation": 0.0,
        "law18_mpu_tau": taus,
        "quiet_chat_32_passthrough": f"{quiet_chat_ok}/32",
        "quiet_conceptual_py_32_passthrough": f"{quiet_py_ok}/32",
        "max_chat_kl_bits": chat_kl_bits,
        "chat_kl_measured": False,
        "chat_passthrough_rate": round(quiet_chat_ok / 32, 4),
        "cruxeval_o": {
            "n": len(rows_o),
            "blind_route_acc": round(o_routed / len(rows_o), 4),
            "base_1shot_acc": round(o_base_hits / len(rows_o), 4),
            "blind_ncpu_organ16_acc": round(o_ncpu_hits / len(rows_o), 4),
            "gain_pp": round(100.0 * (o_ncpu_hits - o_base_hits) / len(rows_o), 2),
        },
        "cruxeval_i": {
            "n": len(rows_i),
            "bare_sandbox_only_acc": 0.0,
            "base_1shot_acc": round(i_base_hits / len(rows_i), 4),
            "ncpu_organ16_closed_loop_k4_acc": round(i_loop_hits / len(rows_i), 4),
            "gain_pp": round(100.0 * (i_loop_hits - i_base_hits) / len(rows_i), 2),
            "avg_cycles": round(float(np.mean(cycles_used)), 2),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model, tok, mpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def eval_qwen4_55b_cruxeval(
    rows_o: list[dict[str, Any]],
    rows_i: list[dict[str, Any]],
    synth_exec_prompts: list[str],
    org16: SandboxedPythonExecCoprocessor,
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n{'='*78}\n[v66C CRUXEval] Host=Qwen4-55.5B (Quantized MoE GGUF)\n{'='*78}", flush=True)
    bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev, llama_server_exe=SRV_EXE, port=18866)
    bridge.start()
    try:
        def get_embs(prompts: list[str]) -> torch.Tensor:
            return torch.stack([torch.tensor(bridge.embed_single(p), dtype=torch.float32) for p in prompts], dim=0)

        def ask_55b(prompt: str, max_tokens: int = 80) -> str:
            txt, _ = bridge.chat_complete(
                prompt,
                system="You are a precise Python expert. Follow the requested tag format strictly with zero extra prose.",
                max_tokens=max_tokens,
                temperature=0.0,
                think=False,
            )
            return txt.strip()

        quiet_train = list(QUIET_TRAIN_PROMPTS) + list(SYNTH_CONCEPTUAL_TRAIN)
        h_q_tr = get_embs(quiet_train)
        h_e_tr = get_embs(synth_exec_prompts)
        mpu, taus = train_organ16_mpu(h_q_tr, h_e_tr, dev)
        torch.save(
            {
                "state_dict": mpu.state_dict(),
                "d_in": int(h_q_tr.shape[-1]),
                "n_slots": 2,
                "min_prob": mpu.min_prob,
                "slot_names": ["QUIET_HOST", "Organ16_PythonExecVM"],
                "taus": taus,
            },
            CKPT_V66 / "organ16_cruxeval_mpu_55b.pt",
        )
        print(f"  [MPU 55.5B] Saved organ16_cruxeval_mpu_55b.pt | tau_1={taus}", flush=True)

        o_prompts = [format_crux_o_prompt(r["code"], r["input"]) for r in rows_o]
        quiet_eval_prompts = list(UNSEEN_KL_32P) + list(CONCEPTUAL_PY_QUIET_32)
        h_o = get_embs(o_prompts)
        h_qe = get_embs(quiet_eval_prompts)
        s_o, _, _, _ = mpu.route_batch(h_o.to(dev), use_law18=True)
        s_qe, _, _, _ = mpu.route_batch(h_qe.to(dev), use_law18=True)

        quiet_chat_ok = int((s_qe[:32] == 0).sum().item())
        quiet_py_ok = int((s_qe[32:] == 0).sum().item())
        o_routed = int((s_o == 1).sum().item())
        chat_kl_bits = None  # not measured; see routing pass-through (D-KL-ASSIGNED)

        o_base_hits = 0
        o_ncpu_hits = 0
        for idx, r in enumerate(rows_o):
            pred_base = parse_tagged_expr(ask_55b(o_prompts[idx]), "ANSWER")
            b_ok = expr_equal(pred_base, r["output"])
            o_base_hits += int(b_ok)
            if int(s_o[idx].item()) == 1:
                code_e, arg_e = extract_exec_code_and_arg(o_prompts[idx])
                ex = org16.execute_forward(code_e or "", arg_e or "")
                n_ok = bool(ex["ok"] and expr_equal(str(ex["result_repr"]), r["output"]))
                o_ncpu_hits += int(n_ok)
            else:
                o_ncpu_hits += int(b_ok)

        print(
            f"  [55.5B CRUXEval-O N={len(rows_o)}] Route={o_routed}/{len(rows_o)} | QuietChat={quiet_chat_ok}/32 | QuietPy={quiet_py_ok}/32 "
            f"| Base={100*o_base_hits/len(rows_o):.1f}% -> BlindNCPU={100*o_ncpu_hits/len(rows_o):.1f}%",
            flush=True,
        )

        i_base_hits = 0
        i_loop_hits = 0
        cycles_used = []
        for idx, r in enumerate(rows_i):
            history: list[tuple[str, str]] = []
            solved = False
            for cyc in range(1, 5):
                pr = format_crux_i_prompt(r["code"], r["output"], history if history else None)
                cand_args = parse_tagged_expr(ask_55b(pr), "ARGS")
                ver = org16.verify_inverse(r["code"], cand_args, r["output"])
                if cyc == 1 and ver.get("exact_match"):
                    i_base_hits += 1
                if ver.get("exact_match"):
                    solved = True
                    cycles_used.append(cyc)
                    break
                history.append((cand_args, str(ver.get("feedback", "Mismatch"))))
            if solved:
                i_loop_hits += 1
            else:
                cycles_used.append(4)
            if (idx + 1) % 25 == 0:
                print(
                    f"    [55.5B CRUXEval-I {idx+1:3d}/{len(rows_i)}] Base1Shot={100*i_base_hits/(idx+1):5.1f}% "
                    f"-> NCPU+Organ16(K<=4)={100*i_loop_hits/(idx+1):5.1f}%",
                    flush=True,
                )

        return {
            "model_id": "Qwen4-35B-A3B-Q4_K_M (55.5B Quantized MoE)",
            "base_weight_mutation": 0.0,
            "law18_mpu_tau": taus,
            "quiet_chat_32_passthrough": f"{quiet_chat_ok}/32",
            "quiet_conceptual_py_32_passthrough": f"{quiet_py_ok}/32",
            "max_chat_kl_bits": chat_kl_bits,
            "chat_kl_measured": False,
            "chat_passthrough_rate": round(quiet_chat_ok / 32, 4),
            "cruxeval_o": {
                "n": len(rows_o),
                "blind_route_acc": round(o_routed / len(rows_o), 4),
                "base_1shot_acc": round(o_base_hits / len(rows_o), 4),
                "blind_ncpu_organ16_acc": round(o_ncpu_hits / len(rows_o), 4),
                "gain_pp": round(100.0 * (o_ncpu_hits - o_base_hits) / len(rows_o), 2),
            },
            "cruxeval_i": {
                "n": len(rows_i),
                "bare_sandbox_only_acc": 0.0,
                "base_1shot_acc": round(i_base_hits / len(rows_i), 4),
                "ncpu_organ16_closed_loop_k4_acc": round(i_loop_hits / len(rows_i), 4),
                "gain_pp": round(100.0 * (i_loop_hits - i_base_hits) / len(rows_i), 2),
                "avg_cycles": round(float(np.mean(cycles_used)), 2),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        bridge.stop()


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = [json.loads(ln) for ln in CRUX_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Deterministic stratified sample of 100 CRUXEval-O (indices 0, 8, 16, ...) and 100 CRUXEval-I (indices 4, 12, 20, ...)
    rows_o = [all_rows[i] for i in range(0, 800, 8)]
    rows_i = [all_rows[i] for i in range(4, 800, 8)]
    assert len(rows_o) == 100 and len(rows_i) == 100
    synth_exec = gen_synth_exec_prompts(n=80, seed=77)
    org16 = SandboxedPythonExecCoprocessor(timeout_sec=1.5)

    species: dict[str, Any] = {}
    species["Qwen2.5-1.5B"] = eval_hf_model_cruxeval("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", rows_o, rows_i, synth_exec, org16, dev)
    species["Qwen2.5-7B"] = eval_hf_model_cruxeval("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", rows_o, rows_i, synth_exec, org16, dev)
    species["Qwen4-55.5B"] = eval_qwen4_55b_cruxeval(rows_o, rows_i, synth_exec, org16, dev)

    all_i_gains = [species[k]["cruxeval_i"]["gain_pp"] for k in species]
    all_o_accs = [species[k]["cruxeval_o"]["blind_ncpu_organ16_acc"] for k in species]
    doc: dict[str, Any] = {
        "schema": "cortex.v66c.organ16_cruxeval.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "benchmark": "Official Meta AI CRUXEval (facebookresearch/cruxeval)",
        "zero_cruxeval_training_leakage": True,
        "total_cruxeval_evaluations": 600,
        "species": species,
        "verdict": "STRONG_PASS" if (min(all_i_gains) >= 15.0 and min(all_o_accs) >= 0.90) else "PARTIAL_PASS",
    }
    sha = hashlib.sha256(json.dumps(doc, indent=2).encode("utf-8")).hexdigest()
    doc["receipt_sha256"] = sha
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n[DONE v66C] Sealed {OUT_JSON} | Verdict={doc['verdict']} | Elapsed={doc['elapsed_seconds']:.1f}s | SHA={sha[:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
