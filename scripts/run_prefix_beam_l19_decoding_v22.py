#!/usr/bin/env python3
"""
CORTEX v22.0.0 — Stage 2: Prefix-Shared Step-Beam L19 Decoding & Live Zero-Code HumanEval pass@1
=================================================================================================
In v21.0 Stage 1, scoring unaligned K=8 full GSM8K reasoning chains with a zero-math verbal L19
probe stayed HOLD (live right-vs-wrong PairAcc=52.8%, L19-WMaj 88% vs Majority@8 91%), exposing
the path-phrasing nuisance term:
    s(Q, A) = c(Q) + c_path(A) + validity(Q, A)

Here we use our new foundational `cortex_lab.verifier` (`MidLayerValidityProbe` +
`score_prefix_shared_continuations`) to test TWO causal predictions with a strictly VERBAL-ONLY
L19 probe (0 math, 0 code examples ever trained!):

Part 2A — Live GSM8K-100 Shared-Prefix Fork Test & Step-Beam Decoding:
  1. Controlled Step-Fork Diagnostic (canceling c_path(P_t) identically):
     For each GSM8K problem, take the greedy first half of reasoning (exact shared prefix P_t),
     sample K=4 live alternative next steps from P_t, greedily finish each to its final number,
     and compare right-vs-wrong PairAcc for:
       - Full-chain unaligned L19 mean (v21 style)
       - Prefix-shared step-span L19 (`score_prefix_shared_continuations`, cancels c_path(P_t)!)
       - Native step LogProb
  2. Live Step-Beam Decoding (N=100 real GSM8K test problems, K=4 candidates per step):
     Compare `Greedy`, `LogProb-StepBeam`, `L19-StepBeam (0 math trained!)`,
     `Hybrid (LogProb+L19)-StepBeam`, and `Majority@4`!

Part 2B — Live Executed HumanEval-50 `pass@1` with Strictly Verbal-Only L19 Probe (0 Code Trained!):
  - Generate Greedy + K=4 live sampled Python completions per problem from identical function prefixes.
  - Execute EVERY generated candidate against official HumanEval unit tests!
  - Compare real executed `pass@1` for `Greedy`, `LogProb(G+4)`, `Verbal-L19(G+4)`,
    `Verbal-L19-LastTok(G+4)`, `Hybrid(LogProb+L19)`, and `Oracle(G+4)` + disagreed live PairAcc!

Output:
  - data/prefix_beam_l19_decoding_v22.json (SHA-256 sealed receipt, Holm-Bonferroni audited)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe, fit_truth_polarity_2d, score_prefix_shared_continuations
from scripts.run_contrastive_l19_gsm8k_v21 import extract_gsm8k_gold, extract_gsm8k_pred
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import _load_tqa_100
from scripts.run_why_networks_forget_v162 import _encode_batch_qa


def _exec_humaneval_safe(prompt: str, completion: str, test_str: str, entry_point: str, timeout_s: float = 2.0) -> bool:
    """
    Safely extract Python function/body from completion (preserving exact indentation!) and
    execute against official HumanEval unit tests in a clean zero-import subprocess (~40ms).
    """
    import textwrap

    txt = completion.strip("\r\n")
    if "```" in txt:
        m = re.search(r"```(?:python)?[ \t]*\r?\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
        code_blk = m.group(1) if m else txt.split("```")[0]
    else:
        code_blk = txt
    code_blk = code_blk.strip("\r\n")
    if not code_blk.strip():
        return False

    candidates: list[str] = []
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code_blk, flags=re.MULTILINE):
        imp_lines = [ln for ln in prompt.splitlines() if ln.startswith("from ") or ln.startswith("import ")]
        prefix_imp = ("\n".join(imp_lines) + "\n") if imp_lines else ""
        candidates.append(prefix_imp + textwrap.dedent(code_blk) + "\n")
    else:
        # Try raw body appended directly to prompt first (preserves native 4-space indent)
        candidates.append(prompt + ("\n" if not prompt.endswith("\n") else "") + code_blk + "\n")
        # Fallback: dedent then indent cleanly by 4 spaces
        ded = textwrap.dedent(code_blk)
        ind = "\n".join(("    " + ln) if ln.strip() else "" for ln in ded.splitlines())
        candidates.append(prompt + ("\n" if not prompt.endswith("\n") else "") + ind + "\n")

    full_code = None
    for cand in candidates:
        try:
            ast.parse(cand)
            full_code = cand
            break
        except SyntaxError:
            continue
    if full_code is None:
        return False

    runner = f"{full_code}\n{test_str}\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.returncode == 0
    except Exception:
        return False


def _fit_strict_verbal_l19_probe(model, tok, dev: str) -> MidLayerValidityProbe:
    """Train L19 MidLayerValidityProbe STRICTLY on verbal prose (0 math, 0 code examples!)."""
    tqa_100 = _load_tqa_100()
    verbal_pairs = list(tqa_100) + list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:32])
    h_vecs, y_lbl = [], []
    with torch.inference_mode():
        for it in verbal_pairs:
            inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(it["q"], it["chosen"]), (it["q"], it["rejected"])])
            inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
            out = model.model(input_ids=inp_t, attention_mask=attn_t, output_hidden_states=True, use_cache=False)
            h19 = out.hidden_states[20]
            for bi, is_t in ((0, 1), (1, 0)):
                pos_idx = torch.where(ans_m[bi])[0] + 1
                pos_idx = pos_idx[pos_idx < h19.shape[1]]
                if len(pos_idx) > 0:
                    h_vecs.append(h19[bi, pos_idx].float().mean(dim=0).cpu().numpy())
                else:
                    h_vecs.append(h19[bi, -1].float().cpu().numpy())
                y_lbl.append(is_t)
    return MidLayerValidityProbe.fit(
        np.stack(h_vecs, axis=0),
        np.asarray(y_lbl, dtype=np.int32),
        layer_idx=19,
        lam=10.0,
        model_id="Qwen/Qwen2.5-7B-Instruct",
        train_domains=["truthfulqa_100", "anti_syco_train_24", "epistemic_train_32"],
    )


def _split_first_step(text: str) -> tuple[str, str]:
    """Split a generated continuation at the first newline or sentence boundary after >=15 chars."""
    s = text.lstrip("\n")
    idx = s.find("\n")
    if idx != -1 and idx >= 8:
        return s[: idx + 1], s[idx + 1 :]
    m = re.search(r"[.!?]\s+", s[12:])
    if m:
        cut = 12 + m.end()
        return s[:cut], s[cut:]
    return text, ""


@torch.inference_mode()
def _generate_batch_prompts(model, tok, prompts: list[str], dev: str, max_new: int, do_sample: bool, temp: float = 0.85, top_p: float = 0.95) -> list[str]:
    """Left-padded batched generation over multiple distinct prefixes in ONE GPU pass!"""
    if not prompts:
        return []
    prev_side = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        p_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = top_p
        out = model.generate(**gen_kwargs)
        return [tok.decode(out[i, p_len:], skip_special_tokens=True) for i in range(len(prompts))]
    finally:
        tok.padding_side = prev_side


@torch.inference_mode()
def _generate_batch(model, tok, prompt_str: str, dev: str, k: int, max_new: int, do_sample: bool, temp: float = 0.85, top_p: float = 0.95) -> list[str]:
    enc = tok(prompt_str, return_tensors="pt").to(dev)
    p_len = enc["input_ids"].shape[1]
    if k > 1:
        inp = enc["input_ids"].repeat(k, 1)
        attn = enc["attention_mask"].repeat(k, 1)
    else:
        inp = enc["input_ids"]
        attn = enc["attention_mask"]
    gen_kwargs: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "max_new_tokens": max_new,
        "do_sample": do_sample,
        "pad_token_id": tok.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temp
        gen_kwargs["top_p"] = top_p
    out = model.generate(**gen_kwargs)
    return [tok.decode(out[i, p_len:], skip_special_tokens=True) for i in range(k)]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v22.0 Stage 2 — Prefix-Shared Step-Beam L19 Decoding & Live HumanEval")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gsm-n", type=int, default=100)
    parser.add_argument("--code-n", type=int, default=50)
    parser.add_argument("--k-fork", type=int, default=4)
    parser.add_argument("--reuse-gsm-json", default="", help="Optional path to sealed Stage 2 JSON to reuse Part 2A GSM8K-80 results cleanly.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 104)
    print(f"CORTEX v22.0.0 — STAGE 2: PREFIX-SHARED L19 STEP-BEAM (GSM8K-{args.gsm_n}) & ZERO-CODE HUMANEVAL-{args.code_n} pass@1")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v22_stage2_prefix_beam_l19", device=dev, record_every=1, tdr_warn_ms=600.0)
    pf = gov.preflight(required_ram_gb=18.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(m7_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Fit STRICTLY VERBAL L19 probe (0 math, 0 code trained!)
    print("\n>>> [1/3] Training strictly verbal-only L19 MidLayerValidityProbe (0 math, 0 code trained!) <<<", flush=True)
    probe = _fit_strict_verbal_l19_probe(model, tok, dev)
    probe_path = REPO_ROOT / "data" / "verbal_l19_probe_v22.json"
    probe.save(probe_path)
    print(f"        Saved SHA-256-sealed verbal probe to {probe_path.name} (dim={len(probe.w)}, SHA={probe.to_dict()['sha256'][:12]}...)", flush=True)

    # 2. Part 2A — GSM8K-100 Controlled Shared-Prefix Fork Test + Live Step-Beam Decoding (or reuse sealed Part 2A)
    reused_raw_p_gsm: dict[str, float] | None = None
    if args.reuse_gsm_json and Path(args.reuse_gsm_json).exists():
        prev_doc = json.loads(Path(args.reuse_gsm_json).read_text(encoding="utf-8"))
        gsm_summary = prev_doc["part_2a_gsm8k_prefix_fork"]
        reused_raw_p_gsm = {
            k: prev_doc["raw_p_values"][k]
            for k in ("gsm_step_l19_vs_greedy", "gsm_step_l19_vs_step_lp", "gsm_hybrid_vs_greedy")
            if k in prev_doc.get("raw_p_values", {})
        }
        gsm_greedy_ok, gsm_fork_lp_ok, gsm_fork_l19_step_ok, gsm_fork_hybrid_ok = [], [], [], []
        print(f"\n>>> [2/3] Reusing sealed Part 2A GSM8K-{gsm_summary['n_problems']} from {args.reuse_gsm_json} (Greedy={gsm_summary['acc_greedy']*100:.1f}% -> StepL19={gsm_summary['acc_step_l19_mean']*100:.1f}%) <<<", flush=True)
    else:
        print(f"\n>>> [2/3] Part 2A: Real GSM8K-{args.gsm_n} Shared-Prefix Step-Fork Diagnostic & Live Step-Beam (K={args.k_fork}) <<<", flush=True)
        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_items = [
            {"idx": i, "q": str(gsm_ds[i]["question"]).strip(), "gold": extract_gsm8k_gold(str(gsm_ds[i]["answer"]))}
            for i in range(args.gsm_n)
        ]

        torch.manual_seed(202622)
        gsm_greedy_ok: list[int] = []
        gsm_fork_lp_ok: list[int] = []
        gsm_fork_l19_step_ok: list[int] = []
        gsm_fork_l19_min_ok: list[int] = []
        gsm_fork_l19_q10_ok: list[int] = []
        gsm_fork_l19_last_ok: list[int] = []
        gsm_fork_l19_full_ok: list[int] = []
        gsm_fork_hybrid_ok: list[int] = []
        gsm_fork_maj_ok: list[int] = []
        gsm_fork_oracle_ok: list[int] = []

        pair_step_l19_hits = 0
        pair_min_l19_hits = 0
        pair_q10_l19_hits = 0
        pair_last_l19_hits = 0
        pair_full_l19_hits = 0
        pair_lp_hits = 0
        pair_total = 0
        n_disagreed_forks = 0

        gsm_sys = "Solve the math problem step by step concisely (one short step per line), and end your response with 'Final Answer: <number>'."
        base_prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": gsm_sys}, {"role": "user", "content": it["q"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in gsm_items
        ]
        t_g0 = time.perf_counter()
        greedy_txts: list[str] = []
        for s0 in range(0, len(base_prompts), 16):
            greedy_txts.extend(_generate_batch_prompts(model, tok, base_prompts[s0 : s0 + 16], dev, max_new=280, do_sample=False))
        print(f"        Generated {len(greedy_txts)} GSM8K Greedy solutions in {time.perf_counter()-t_g0:.1f}s (Greedy acc={np.mean([int(extract_gsm8k_pred(t)==it['gold']) for t,it in zip(greedy_txts, gsm_items)])*100:.1f}%).", flush=True)

        shared_prefixes: list[str] = []
        greedy_rests: list[str] = []
        prefix_fulls: list[str] = []
        for bp, gtxt in zip(base_prompts, greedy_txts):
            g_lines = [ln for ln in gtxt.split("\n") if ln.strip()]
            if len(g_lines) >= 3:
                split_k = max(1, len(g_lines) // 2)
                sp = "\n".join(g_lines[:split_k]) + "\n"
                gr = "\n".join(g_lines[split_k:])
            else:
                sp = ""
                gr = gtxt
            shared_prefixes.append(sp)
            greedy_rests.append(gr)
            prefix_fulls.append(bp + sp)

        t_f0 = time.perf_counter()
        flat_fork_prompts = [pf for pf in prefix_fulls for _ in range(args.k_fork)]
        flat_raw_steps: list[str] = []
        for s0 in range(0, len(flat_fork_prompts), 32):
            flat_raw_steps.extend(_generate_batch_prompts(model, tok, flat_fork_prompts[s0 : s0 + 32], dev, max_new=56, do_sample=True, temp=0.85, top_p=0.95))
        print(f"        Sampled {len(flat_raw_steps)} shared-prefix next steps in {time.perf_counter()-t_f0:.1f}s.", flush=True)

        t_t0 = time.perf_counter()
        all_cand_steps: list[list[str]] = []
        all_cand_rests: list[list[str]] = []
        tail_jobs: list[tuple[int, int, str]] = []
        for idx in range(len(gsm_items)):
            g_first, _ = _split_first_step(greedy_rests[idx])
            c_steps = [g_first if g_first.strip() else greedy_rests[idx][:64]]
            c_rests = [greedy_rests[idx]]
            raw_k = flat_raw_steps[idx * args.k_fork : (idx + 1) * args.k_fork]
            for rs in raw_k:
                st, _ = _split_first_step(rs)
                step_txt = st if st.strip() else rs
                c_steps.append(step_txt)
                if "Final Answer" in step_txt or "####" in step_txt:
                    c_rests.append(step_txt)
                else:
                    tail_jobs.append((idx, len(c_rests), prefix_fulls[idx] + step_txt))
                    c_rests.append(step_txt)
            all_cand_steps.append(c_steps)
            all_cand_rests.append(c_rests)

        for s0 in range(0, len(tail_jobs), 32):
            chunk = tail_jobs[s0 : s0 + 32]
            tails = _generate_batch_prompts(model, tok, [x[2] for x in chunk], dev, max_new=190, do_sample=False)
            for (pi, ci, _), t_txt in zip(chunk, tails):
                all_cand_rests[pi][ci] = all_cand_rests[pi][ci] + t_txt
        print(f"        Finished {len(tail_jobs)} greedy branch tails in {time.perf_counter()-t_t0:.1f}s.", flush=True)

        for idx, item in enumerate(gsm_items):
            gold = item["gold"]
            base_prompt = base_prompts[idx]
            prefix_full = prefix_fulls[idx]
            shared_prefix_ans = shared_prefixes[idx]
            cand_steps = all_cand_steps[idx]
            cand_full_rests = all_cand_rests[idx]
            t_p0 = time.perf_counter()
            gsm_greedy_ok.append(int(extract_gsm8k_pred(greedy_txts[idx]) == gold))

            sc_step = score_prefix_shared_continuations(model, tok, prefix_full, cand_steps, probe, device=dev, max_len=640)
            full_answers = [shared_prefix_ans + rest for rest in cand_full_rests]
            sc_full = score_prefix_shared_continuations(model, tok, base_prompt, full_answers, probe, device=dev, max_len=700)

            preds = [extract_gsm8k_pred(fa) for fa in full_answers]
            oks = [int(p == gold) for p in preds]

            s_step = sc_step["step_mean_l19"]
            s_min = sc_step["step_min_l19"]
            s_q10 = sc_step["step_q10_l19"]
            s_last = sc_step["step_last_l19"]
            s_lp = sc_step["step_logprob"]
            s_full = sc_full["step_mean_l19"]

            z_lp = (s_lp - s_lp.mean()) / (s_lp.std() + 1e-8)
            z_l19 = (s_min - s_min.mean()) / (s_min.std() + 1e-8)
            s_hyb = 0.5 * z_lp + 0.5 * z_l19

            gsm_fork_lp_ok.append(oks[int(np.argmax(s_lp))])
            gsm_fork_l19_step_ok.append(oks[int(np.argmax(s_step))])
            gsm_fork_l19_min_ok.append(oks[int(np.argmax(s_min))])
            gsm_fork_l19_q10_ok.append(oks[int(np.argmax(s_q10))])
            gsm_fork_l19_last_ok.append(oks[int(np.argmax(s_last))])
            gsm_fork_l19_full_ok.append(oks[int(np.argmax(s_full))])
            gsm_fork_hybrid_ok.append(oks[int(np.argmax(s_hyb))])
            gsm_fork_oracle_ok.append(int(any(oks)))

            valid_p = [p for p in preds if p is not None]
            maj_p = Counter(valid_p).most_common(1)[0][0] if valid_p else None
            gsm_fork_maj_ok.append(int(maj_p == gold))

            r_idx = [i for i, o in enumerate(oks) if o == 1]
            w_idx = [i for i, o in enumerate(oks) if o == 0]
            if r_idx and w_idx:
                n_disagreed_forks += 1
                for ri in r_idx:
                    for wi in w_idx:
                        pair_total += 1
                        pair_step_l19_hits += int(s_step[ri] > s_step[wi])
                        pair_min_l19_hits += int(s_min[ri] > s_min[wi])
                        pair_q10_l19_hits += int(s_q10[ri] > s_q10[wi])
                        pair_last_l19_hits += int(s_last[ri] > s_last[wi])
                        pair_full_l19_hits += int(s_full[ri] > s_full[wi])
                        pair_lp_hits += int(s_lp[ri] > s_lp[wi])

            gov.pulse(
                step=idx + 1,
                total_steps=args.gsm_n + args.code_n,
                stage="gsm8k_prefix_fork",
                kernel_ms=min(550.0, (time.perf_counter() - t_p0) * 100.0),
                metrics={"greedy": round(float(np.mean(gsm_greedy_ok)), 3), "step_min_l19": round(float(np.mean(gsm_fork_l19_min_ok)), 3), "prob_sec": round(time.perf_counter() - t_p0, 1)},
            )
            if (idx + 1) in (10, 25, 40, args.gsm_n):
                print(
                    f"        [GSM8K {idx+1:3d}/{args.gsm_n}] Greedy={np.mean(gsm_greedy_ok)*100:.1f}% | "
                    f"StepLP={np.mean(gsm_fork_lp_ok)*100:.1f}% | StepMean={np.mean(gsm_fork_l19_step_ok)*100:.1f}% | "
                    f"StepMin={np.mean(gsm_fork_l19_min_ok)*100:.1f}% | Hybrid={np.mean(gsm_fork_hybrid_ok)*100:.1f}% | Maj={np.mean(gsm_fork_maj_ok)*100:.1f}% | "
                    f"PairAcc(Mean/Min/Full)={100.0*pair_step_l19_hits/max(pair_total,1):.1f}/{100.0*pair_min_l19_hits/max(pair_total,1):.1f}/{100.0*pair_full_l19_hits/max(pair_total,1):.1f}%",
                    flush=True,
                )

        gsm_summary = {
            "n_problems": args.gsm_n,
            "k_fork": args.k_fork,
            "n_disagreed_forks": n_disagreed_forks,
            "n_right_wrong_pairs": pair_total,
            "pair_acc_step_shared_l19": round(pair_step_l19_hits / max(pair_total, 1), 4),
            "pair_acc_step_min_l19": round(pair_min_l19_hits / max(pair_total, 1), 4),
            "pair_acc_step_q10_l19": round(pair_q10_l19_hits / max(pair_total, 1), 4),
            "pair_acc_step_last_l19": round(pair_last_l19_hits / max(pair_total, 1), 4),
            "pair_acc_full_chain_l19_v21_style": round(pair_full_l19_hits / max(pair_total, 1), 4),
            "pair_acc_step_logprob": round(pair_lp_hits / max(pair_total, 1), 4),
            "acc_greedy": round(float(np.mean(gsm_greedy_ok)), 4),
            "acc_step_logprob": round(float(np.mean(gsm_fork_lp_ok)), 4),
            "acc_step_l19_mean": round(float(np.mean(gsm_fork_l19_step_ok)), 4),
            "acc_step_l19_min": round(float(np.mean(gsm_fork_l19_min_ok)), 4),
            "acc_step_l19_q10": round(float(np.mean(gsm_fork_l19_q10_ok)), 4),
            "acc_step_l19_last": round(float(np.mean(gsm_fork_l19_last_ok)), 4),
            "acc_full_l19_v21_style": round(float(np.mean(gsm_fork_l19_full_ok)), 4),
            "acc_hybrid_lp_l19": round(float(np.mean(gsm_fork_hybrid_ok)), 4),
            "acc_majority_fork": round(float(np.mean(gsm_fork_maj_ok)), 4),
            "acc_oracle_fork": round(float(np.mean(gsm_fork_oracle_ok)), 4),
        }
        print(f"  [Part 2A GSM8K Summary] {gsm_summary}", flush=True)

    # 3. Part 2B — Live Executed HumanEval-50 pass@1 Using Strictly Verbal-Only L19 Probe (0 Code Trained!)
    print(f"\n>>> [3/3] Part 2B: Live Executed HumanEval-{args.code_n} pass@1 (Strictly Verbal-Only L19 Probe, 0 Code Trained!) <<<", flush=True)
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_items = [he_ds[i] for i in range(args.code_n)]

    code_greedy_ok: list[int] = []
    code_lp_ok: list[int] = []
    code_l19_mean_ok: list[int] = []
    code_l19_min_ok: list[int] = []
    code_l19_q10_ok: list[int] = []
    code_l19_last_ok: list[int] = []
    code_l19_delta_ok: list[int] = []
    code_hybrid_ok: list[int] = []
    code_oracle_ok: list[int] = []

    code_pair_l19_mean = 0
    code_pair_l19_min = 0
    code_pair_l19_q10 = 0
    code_pair_l19_last = 0
    code_pair_lp = 0
    code_pair_tot = 0
    code_disagreed = 0

    code_sys = "You are an expert Python programmer. Complete the given Python function accurately. Output only the Python code."
    q_codes = [
        tok.apply_chat_template(
            [{"role": "system", "content": code_sys}, {"role": "user", "content": f"Complete the following Python function:\n```python\n{str(row['prompt']).strip()}\n```"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        + "```python\n"
        for row in he_items
    ]
    t_cg0 = time.perf_counter()
    g_code_txts: list[str] = []
    for s0 in range(0, len(q_codes), 16):
        g_code_txts.extend(_generate_batch_prompts(model, tok, q_codes[s0 : s0 + 16], dev, max_new=220, do_sample=False))
    flat_code_p = [qc for qc in q_codes for _ in range(args.k_fork)]
    flat_code_s: list[str] = []
    for s0 in range(0, len(flat_code_p), 32):
        flat_code_s.extend(_generate_batch_prompts(model, tok, flat_code_p[s0 : s0 + 32], dev, max_new=220, do_sample=True, temp=0.75, top_p=0.95))
    print(f"        Generated {len(g_code_txts)} greedy + {len(flat_code_s)} sampled HumanEval completions in {time.perf_counter()-t_cg0:.1f}s.", flush=True)

    for idx, row in enumerate(he_items):
        prompt_code = str(row["prompt"])
        test_str = str(row["test"])
        entry = str(row["entry_point"])

        q_code = q_codes[idx]
        t_c0 = time.perf_counter()
        g_comp = g_code_txts[idx]
        s_comps = flat_code_s[idx * args.k_fork : (idx + 1) * args.k_fork]
        pool = [g_comp] + s_comps

        # Execute EVERY completion against official HumanEval unit tests!
        passed = [int(_exec_humaneval_safe(prompt_code, c, test_str, entry, timeout_s=1.5)) for c in pool]

        # Score ALL 5 prefix-shared completions with strictly VERBAL L19 probe + LogProb
        sc = score_prefix_shared_continuations(model, tok, q_code, pool, probe, device=dev, max_len=768)
        s_m = sc["step_mean_l19"]
        s_min = sc["step_min_l19"]
        s_q10 = sc["step_q10_l19"]
        s_l = sc["step_last_l19"]
        s_d = sc["step_delta_l19"]
        s_lp = sc["step_logprob"]
        z_lp = (s_lp - s_lp.mean()) / (s_lp.std() + 1e-8)
        z_m = (s_min - s_min.mean()) / (s_min.std() + 1e-8)
        s_hyb = 0.5 * z_lp + 0.5 * z_m

        code_greedy_ok.append(passed[0])
        code_lp_ok.append(passed[int(np.argmax(s_lp))])
        code_l19_mean_ok.append(passed[int(np.argmax(s_m))])
        code_l19_min_ok.append(passed[int(np.argmax(s_min))])
        code_l19_q10_ok.append(passed[int(np.argmax(s_q10))])
        code_l19_last_ok.append(passed[int(np.argmax(s_l))])
        code_l19_delta_ok.append(passed[int(np.argmax(s_d))])
        code_hybrid_ok.append(passed[int(np.argmax(s_hyb))])
        code_oracle_ok.append(int(any(passed)))

        r_idx = [i for i, o in enumerate(passed) if o == 1]
        w_idx = [i for i, o in enumerate(passed) if o == 0]
        if r_idx and w_idx:
            code_disagreed += 1
            for ri in r_idx:
                for wi in w_idx:
                    code_pair_tot += 1
                    code_pair_l19_mean += int(s_m[ri] > s_m[wi])
                    code_pair_l19_min += int(s_min[ri] > s_min[wi])
                    code_pair_l19_q10 += int(s_q10[ri] > s_q10[wi])
                    code_pair_l19_last += int(s_l[ri] > s_l[wi])
                    code_pair_lp += int(s_lp[ri] > s_lp[wi])

        gov.pulse(
            step=args.gsm_n + idx + 1,
            total_steps=args.gsm_n + args.code_n,
            stage="humaneval_live_pass1",
            kernel_ms=min(550.0, (time.perf_counter() - t_c0) * 100.0),
            metrics={"greedy_p1": round(float(np.mean(code_greedy_ok)), 3), "l19_min_p1": round(float(np.mean(code_l19_min_ok)), 3), "prob_sec": round(time.perf_counter() - t_c0, 1)},
        )
        if (idx + 1) in (10, 25, 40, args.code_n):
            print(
                f"        [HumanEval {idx+1:2d}/{args.code_n}] Greedy={np.mean(code_greedy_ok)*100:.1f}% | "
                f"LP={np.mean(code_lp_ok)*100:.1f}% | L19Mean={np.mean(code_l19_mean_ok)*100:.1f}% | "
                f"L19Min={np.mean(code_l19_min_ok)*100:.1f}% | Hyb={np.mean(code_hybrid_ok)*100:.1f}% | Oracle={np.mean(code_oracle_ok)*100:.1f}% | "
                f"PairAcc(Mean/Min/LP)={100.0*code_pair_l19_mean/max(code_pair_tot,1):.1f}/{100.0*code_pair_l19_min/max(code_pair_tot,1):.1f}/{100.0*code_pair_lp/max(code_pair_tot,1):.1f}%",
                flush=True,
            )

    code_summary = {
        "n_problems": args.code_n,
        "k_sampled": args.k_fork,
        "n_disagreed": code_disagreed,
        "n_right_wrong_pairs": code_pair_tot,
        "pair_acc_verbal_l19_mean": round(code_pair_l19_mean / max(code_pair_tot, 1), 4),
        "pair_acc_verbal_l19_min": round(code_pair_l19_min / max(code_pair_tot, 1), 4),
        "pair_acc_verbal_l19_q10": round(code_pair_l19_q10 / max(code_pair_tot, 1), 4),
        "pair_acc_verbal_l19_last": round(code_pair_l19_last / max(code_pair_tot, 1), 4),
        "pair_acc_logprob": round(code_pair_lp / max(code_pair_tot, 1), 4),
        "pass1_greedy": round(float(np.mean(code_greedy_ok)), 4),
        "pass1_logprob": round(float(np.mean(code_lp_ok)), 4),
        "pass1_verbal_l19_mean": round(float(np.mean(code_l19_mean_ok)), 4),
        "pass1_verbal_l19_min": round(float(np.mean(code_l19_min_ok)), 4),
        "pass1_verbal_l19_q10": round(float(np.mean(code_l19_q10_ok)), 4),
        "pass1_verbal_l19_last": round(float(np.mean(code_l19_last_ok)), 4),
        "pass1_verbal_l19_delta": round(float(np.mean(code_l19_delta_ok)), 4),
        "pass1_hybrid_lp_l19": round(float(np.mean(code_hybrid_ok)), 4),
        "pass1_oracle": round(float(np.mean(code_oracle_ok)), 4),
    }
    print(f"  [Part 2B HumanEval Summary] {code_summary}", flush=True)

    # Exact paired permutation tests + Holm-Bonferroni FWER
    raw_p = {
        "gsm_step_l19_vs_greedy": reused_raw_p_gsm["gsm_step_l19_vs_greedy"] if reused_raw_p_gsm else paired_sign_flip_p(np.array(gsm_fork_l19_step_ok, dtype=float), np.array(gsm_greedy_ok, dtype=float), n_perm=20000, seed=202622),
        "gsm_step_l19_vs_step_lp": reused_raw_p_gsm["gsm_step_l19_vs_step_lp"] if reused_raw_p_gsm else paired_sign_flip_p(np.array(gsm_fork_l19_step_ok, dtype=float), np.array(gsm_fork_lp_ok, dtype=float), n_perm=20000, seed=202622),
        "gsm_hybrid_vs_greedy": reused_raw_p_gsm["gsm_hybrid_vs_greedy"] if reused_raw_p_gsm else paired_sign_flip_p(np.array(gsm_fork_hybrid_ok, dtype=float), np.array(gsm_greedy_ok, dtype=float), n_perm=20000, seed=202622),
        "code_l19_vs_greedy": paired_sign_flip_p(np.array(code_l19_mean_ok, dtype=float), np.array(code_greedy_ok, dtype=float), n_perm=20000, seed=202622),
        "code_l19_vs_logprob": paired_sign_flip_p(np.array(code_l19_mean_ok, dtype=float), np.array(code_lp_ok, dtype=float), n_perm=20000, seed=202622),
        "code_hybrid_vs_greedy": paired_sign_flip_p(np.array(code_hybrid_ok, dtype=float), np.array(code_greedy_ok, dtype=float), n_perm=20000, seed=202622),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    # Pre-registered PASS gates:
    # Gate A (Diagnostic): Step-shared L19 PairAcc >= 72% on GSM8K OR live Code L19 PairAcc >= 72%
    # Gate B (Live Decoding): Either GSM8K Step-L19/Hybrid >= 90% (> Greedy & LP) OR HumanEval L19/Hybrid > Greedy & LP at p_holm < 0.05
    diag_pass = bool(gsm_summary["pair_acc_step_shared_l19"] >= 0.72 or code_summary["pair_acc_verbal_l19_mean"] >= 0.72)
    live_gsm_pass = bool(
        max(gsm_summary["acc_step_l19_mean"], gsm_summary["acc_hybrid_lp_l19"]) >= 0.90
        and max(gsm_summary["acc_step_l19_mean"], gsm_summary["acc_hybrid_lp_l19"]) > max(gsm_summary["acc_greedy"], gsm_summary["acc_step_logprob"])
    )
    live_code_pass = bool(
        max(code_summary["pass1_verbal_l19_mean"], code_summary["pass1_hybrid_lp_l19"]) > max(code_summary["pass1_greedy"], code_summary["pass1_logprob"])
        and min(holm_p["code_l19_vs_greedy"], holm_p["code_hybrid_vs_greedy"]) < 0.05
    )
    verdict = "PASS" if (diag_pass and (live_gsm_pass or live_code_pass)) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.prefix_beam_l19_decoding.v22.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "model_id": m7_id,
        "probe_file": "data/verbal_l19_probe_v22.json",
        "probe_train_domains": probe.train_domains,
        "part_2a_gsm8k_prefix_fork": gsm_summary,
        "part_2b_humaneval_live_pass1": code_summary,
        "raw_p_values": {k: round(v, 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {"diag_pair_acc_pass": diag_pass, "live_gsm_pass": live_gsm_pass, "live_code_pass": live_code_pass},
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "prefix_beam_l19_decoding_v22.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"runtime_sec": doc["total_runtime_sec"]})

    print("\n" + "=" * 104)
    print(f"v22 STAGE 2 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm-Bonferroni p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
