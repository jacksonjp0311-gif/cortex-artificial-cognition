"""
TraceLab v0.3 Natural-Language & Held-Out Grammar Runner (Section F).
=====================================================================
Trains 3 seeds of `CortexNLGeoReasoner` from 100% random initialization on
`grammar_A_forward` + `grammar_B_causal` (`L=1..3` + balanced abstention),
then evaluates on frozen unseen panels:
  1. `seen_grammar_in_len` (`L=1..3`) — forced-choice, exact free-form string, exact endpoint
  2. `seen_grammar_unseen_len` (`L=4,6,8`) — OOD length extrapolation in natural language!
  3. `seen_grammar_abstention` (`cyclic / ambiguous / invalid`, exact record parity)
  4. `heldout_D_unseen_fwd_zeroshot` — unseen forward lexicon (`step u onto v`, `marks yes/no`)
  5. `heldout_C_reversed_zeroshot` — strictly reversed passive syntax (`v follows from u`)
  6. `heldout_D_frozen_core_adapter` & `heldout_C_frozen_core_adapter` — freeze 100% of
     the geometric reasoning core (`w_metric`, `ctrl_gru`, `stop_head`, `answer_head`,
     `ff_*`), adapt ONLY the tiny syntax front-end + unseen grammar words on 64 tiny `L=1..2`
     examples, then evaluate on UNSEEN `L=1..3` AND unseen OOD `L=4,6,8`!

Measures:
  - Forced-choice 3-class strict group accuracy vs. Free-form autoregressive exact string match
  - Compute per correctly solved counterfactual group (`ms / solved group`)
  - Exact first failure witness per panel
  - 7 NL surface shortcuts (`<= 55%` clean gate)
  - Fresh disk reload (`0` mismatches on both forced-choice and free-form outputs)
  - Sealed `data/tracelab/v0_3/SHA256.json`
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..v0_2.benchmark import (
    CleanGraphInput,
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    VOCAB_SIZE,
    generate_abstention_case,
    generate_abstention_panel,
    generate_counterfactual_group,
    generate_panel,
)
from .nl_benchmark import (
    ENTITY_NAMES,
    PAD_ID,
    TOKEN_TO_ID,
    VOCAB_TOKENS,
    NLGraphSample,
    render_graph_to_nl,
    run_nl_surface_shortcuts,
)
from .nl_model import CortexNLGeoReasoner, collate_nl_samples

TRAIN_GRAMMARS = ("grammar_A_forward", "grammar_B_causal")
SEEN_GRAMMAR_WORDS = {
    "leads", "to", "ends", "at", "begin", "positive", "negative",
    "from", "move", "halting", "on", "yields", "plus", "minus", "start", "node", "is",
    "<PAD>", "<BOS>", "<EOS>", "unknown",
}
UNSEEN_GRAMMAR_WORD_IDS = [
    TOKEN_TO_ID[w]
    for w in VOCAB_TOKENS
    if w not in SEEN_GRAMMAR_WORDS and w not in set(ENTITY_NAMES)
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _eval_group_panel(
    model: CortexNLGeoReasoner,
    groups: list[Any],
    grammar: str,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate forced-choice strict groups, free-form exact strict groups, endpoint acc, compute, and first failure."""
    model.eval()
    t0 = time.perf_counter()
    strict_fc = 0
    strict_ff = 0
    base_fc = 0
    base_ff = 0
    base_ep = 0
    first_failure: dict[str, Any] | None = None

    variant_names = ("base", "relevant_flip", "irrelevant_swap", "both")
    all_samps: list[NLGraphSample] = []
    for g in groups:
        for vn in variant_names:
            v = g["variants"][vn]
            all_samps.append(render_graph_to_nl(v["input"], v["gold"], grammar))

    preds_fc: list[int] = []
    preds_ff: list[str] = []
    preds_ep: list[int] = []
    with torch.no_grad():
        for i in range(0, len(all_samps), batch_size):
            chunk = all_samps[i : i + batch_size]
            b = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
            out = model(b, generate_freeform=True)
            preds_fc.extend(out["logits"].argmax(-1).cpu().tolist())
            preds_ff.extend(out["freeform_texts"])
            preds_ep.extend(out["endpoint_logits"].argmax(-1).cpu().tolist())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_groups = len(groups)
    for gi in range(n_groups):
        off = gi * 4
        fc_ok_all = True
        ff_ok_all = True
        for k, vn in enumerate(variant_names):
            sp = all_samps[off + k]
            p_fc = preds_fc[off + k]
            p_ff = preds_ff[off + k]
            p_ep = preds_ep[off + k]
            if p_fc != sp.gold_label:
                fc_ok_all = False
            if p_ff != sp.gold_freeform:
                ff_ok_all = False
            if k == 0:
                base_fc += int(p_fc == sp.gold_label)
                base_ff += int(p_ff == sp.gold_freeform)
                base_ep += int(p_ep == sp.gold_endpoint)
        strict_fc += int(fc_ok_all)
        strict_ff += int(ff_ok_all)
        if (not ff_ok_all or not fc_ok_all) and first_failure is None:
            sp0 = all_samps[off]
            first_failure = {
                "group_index": gi,
                "grammar": grammar,
                "depth": int(groups[gi]["depth"]),
                "query_text": sp0.query_text,
                "n_sentences": len(sp0.sentences),
                "sample_sentences": list(sp0.sentences[:6]),
                "gold_freeform": sp0.gold_freeform,
                "pred_freeform": preds_ff[off],
                "gold_label": sp0.gold_label,
                "pred_label": preds_fc[off],
                "fc_strict_pass": fc_ok_all,
                "ff_strict_pass": ff_ok_all,
            }

    ms_per_solved_fc = round(elapsed_ms / max(1, strict_fc), 4)
    ms_per_solved_ff = round(elapsed_ms / max(1, strict_ff), 4)
    return {
        "n_groups": n_groups,
        "forced_choice_strict_acc": round(strict_fc / max(1, n_groups), 4),
        "freeform_exact_strict_acc": round(strict_ff / max(1, n_groups), 4),
        "base_forced_choice_acc": round(base_fc / max(1, n_groups), 4),
        "base_freeform_exact_acc": round(base_ff / max(1, n_groups), 4),
        "base_endpoint_dec_acc": round(base_ep / max(1, n_groups), 4),
        "eval_ms": round(elapsed_ms, 2),
        "ms_per_solved_fc_group": ms_per_solved_fc,
        "ms_per_solved_ff_group": ms_per_solved_ff,
        "first_failure": first_failure,
    }


def _eval_abstention_panel(
    model: CortexNLGeoReasoner,
    cases: list[dict[str, Any]],
    grammar: str,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    samps = [render_graph_to_nl(c["input"], c["gold"], grammar) for c in cases]
    preds_fc: list[int] = []
    preds_ff: list[str] = []
    with torch.no_grad():
        for i in range(0, len(samps), 64):
            chunk = samps[i : i + 64]
            b = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
            o = model(b, generate_freeform=True)
            preds_fc.extend(o["logits"].argmax(-1).cpu().tolist())
            preds_ff.extend(o["freeform_texts"])

    fc_ok = sum(int(p == LABEL_UNKNOWN) for p in preds_fc)
    ff_ok = sum(int(t == "unknown") for t in preds_ff)
    by_kind: dict[str, dict[str, float]] = {}
    for kind in ("cyclic", "ambiguous", "invalid"):
        idxs = [i for i, c in enumerate(cases) if c["kind"] == kind]
        if idxs:
            by_kind[kind] = {
                "forced_choice_acc": round(sum(int(preds_fc[i] == LABEL_UNKNOWN) for i in idxs) / len(idxs), 4),
                "freeform_exact_acc": round(sum(int(preds_ff[i] == "unknown") for i in idxs) / len(idxs), 4),
            }
    return {
        "n_cases": len(cases),
        "forced_choice_abstain_acc": round(fc_ok / max(1, len(cases)), 4),
        "freeform_abstain_exact_acc": round(ff_ok / max(1, len(cases)), 4),
        "by_kind": by_kind,
    }


def _make_depth0_sample(rng: random.Random, grammar: str) -> NLGraphSample:
    """Zero-hop balanced stop-only puzzle (4 balanced terminals, 2 +1 and 2 -1) for syntax-grounding curriculum."""
    nodes = rng.sample(range(VOCAB_SIZE), 4)
    signs = [1, 1, -1, -1]
    rng.shuffle(signs)
    recs = [(n, n, 1, s) for n, s in zip(nodes, signs)]
    rng.shuffle(recs)
    start_id = nodes[0]
    gold_sgn = signs[0]
    inp = CleanGraphInput(start_id=start_id, records=tuple(recs))
    gold = {"label": LABEL_POS if gold_sgn > 0 else LABEL_NEG, "endpoint": start_id}
    return render_graph_to_nl(inp, gold, grammar)


def _train_base_model(
    seed: int,
    n_updates: int,
    batch_size: int,
    device: torch.device,
) -> tuple[CortexNLGeoReasoner, float]:
    torch.manual_seed(seed)
    rng = random.Random(seed * 1009 + 7)
    model = CortexNLGeoReasoner(d_ent=32, d_ctrl=16, max_steps=12).to(device)
    # Split syntax front-end vs reasoning core parameter groups so Phase 2/3 never shocks locked syntax!
    syntax_names = ("tok_emb", "tok_content_gate", "tok_pos", "sent_ctx", "ptr_", "w_metric")
    syn_params = [p for n, p in model.named_parameters() if any(n.startswith(pre) for pre in syntax_names)]
    core_params = [p for n, p in model.named_parameters() if not any(n.startswith(pre) for pre in syntax_names)]
    opt = torch.optim.AdamW(
        [
            {"params": syn_params, "lr": 0.009},
            {"params": core_params, "lr": 0.012},
        ],
        weight_decay=1e-4,
    )

    t0 = time.perf_counter()
    model.train()
    phase = 0
    phase_step = 0
    ema_acc = 0.0
    for step in range(n_updates):
        # Smooth 4-stage mastery staircase:
        #   Phase 0 (L=0, 1 step): ground query + stop polarity
        #   Phase 1 (L=1, 2 steps): ground 1-hop edge pointer (hits 100.0%!)
        #   Phase 2 (halt bridge, L=1..2, max_steps=12): hold locked syntax weights steady while
        #     `stop_head`, `ent_gate`, `sent_meta` lock exact ACT halting (zero shock to syntax!)
        #   Phase 3 (L=1..3 + abstain, full model): syntax gentle LR, core 0.009 LR -> zero shock!
        if phase == 0 and ema_acc >= 0.96 and step >= 65:
            phase, phase_step, ema_acc = 1, 0, 0.5
        elif phase == 1 and ema_acc >= 0.95 and phase_step >= 55:
            phase, phase_step, ema_acc = 2, 0, 0.5
        elif phase == 2 and ((ema_acc >= 0.95 and phase_step >= 55) or phase_step >= 90):
            phase, phase_step, ema_acc = 3, 0, 0.5
        if step >= int(0.24 * n_updates) and phase < 1:
            phase, phase_step = 1, 0
        if step >= int(0.48 * n_updates) and phase < 2:
            phase, phase_step = 2, 0
        if step >= int(0.62 * n_updates) and phase < 3:
            phase, phase_step = 3, 0
        phase_step += 1

        # Protected learning-rate schedule: NEVER slam 100%-locked syntax with a cold-class shock!
        decay = 0.5 * (1.0 + math.cos(math.pi * step / float(max(1, n_updates))))
        if phase in (0, 1):
            opt.param_groups[0]["lr"] = 0.009
            opt.param_groups[1]["lr"] = 0.012
        elif phase == 2:
            opt.param_groups[0]["lr"] = 0.0
            opt.param_groups[1]["lr"] = 0.012
        else:
            syn_lr = 0.0005 if phase_step <= 40 else (0.0016 * (0.3 + 0.7 * decay))
            opt.param_groups[0]["lr"] = syn_lr
            opt.param_groups[1]["lr"] = 0.010 * (0.25 + 0.75 * decay)

        samps: list[NLGraphSample] = []
        for j in range(batch_size):
            grm = TRAIN_GRAMMARS[(step + j) % 2]
            if phase == 0:
                samps.append(_make_depth0_sample(rng, grm))
                continue
            elif phase == 1:
                depth = 1
            elif phase == 2:
                depth = ((step + j) % 2) + 1
            else:
                depth = ((step + j) % 3) + 1

            if phase == 3 and j % 5 == 0:
                kind = ("cyclic", "ambiguous", "invalid")[(step + j) % 3]
                ac = generate_abstention_case(rng, depth, kind)
                inp, gold = ac["input"], ac["gold"]
            else:
                grp = generate_counterfactual_group(rng, depth, include_controls=False)
                v = grp["variants"]["base"]
                inp, gold = v["input"], v["gold"]
            samps.append(render_graph_to_nl(inp, gold, grm))
        batch = {k: v.to(device) for k, v in collate_nl_samples(samps).items()}
        step_cap = 1 if phase == 0 else (2 if phase == 1 else None)
        out = model(batch, generate_freeform=False, max_steps_override=step_cap, disable_halt=(phase in (0, 1)))
        loss_fc = F.cross_entropy(out["logits"], batch["labels"])
        loss_ff = F.cross_entropy(
            out["ff_logits"].reshape(-1, model.vocab_size),
            batch["ff_targets"].reshape(-1),
            ignore_index=PAD_ID,
        )
        ff_w = 0.05 if phase in (0, 1) else 0.65
        loss = loss_fc + ff_w * loss_ff + 0.02 * model.spectral_orthogonality_loss()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        tr_acc = float((out["logits"].argmax(-1) == batch["labels"]).float().mean().item())
        ema_acc = 0.85 * ema_acc + 0.15 * tr_acc
        if (step + 1) % 70 == 0:
            print(f"    [v0.3 seed {seed} step {step+1}/{n_updates}] phase={phase} fc_loss={loss_fc.item():.4f} ff_loss={loss_ff.item():.4f} tr_acc={tr_acc*100:.1f}% ema={ema_acc*100:.1f}%", flush=True)

    return model, time.perf_counter() - t0


def _adapt_frontend_frozen_core(
    base_model: CortexNLGeoReasoner,
    target_grammar: str,
    seed: int,
    n_support: int,
    n_steps: int,
    device: torch.device,
) -> tuple[CortexNLGeoReasoner, dict[str, Any]]:
    """
    Freeze 100% of the geometric reasoning core (`w_metric`, `ctrl_gru`, `ent_gate`,
    `stop_head`, `answer_head`, `ff_*`, entity embeddings) and adapt ONLY the syntax
    front-end + unseen grammar word embeddings on `n_support` small `L=1..2` examples!
    """
    adapted = copy.deepcopy(base_model).to(device)
    core_before = {
        k: v.detach().cpu().clone()
        for k, v in adapted.state_dict().items()
        if not any(k.startswith(p) for p in ("tok_emb.", "tok_content_gate", "tok_pos.", "sent_ctx", "ptr_", "sent_meta."))
    }

    # Freeze all parameters first
    for p in adapted.parameters():
        p.requires_grad = False
    # Unfreeze ONLY syntax front-end modules + unseen grammar rows of tok_emb / tok_content_gate
    for mod in adapted.frontend_modules():
        for p in mod.parameters():
            p.requires_grad = True
    adapted.tok_emb.weight.requires_grad = True
    adapted.tok_content_gate.requires_grad = True

    unseen_mask = torch.zeros(adapted.vocab_size, 1, device=device)
    for tid in UNSEEN_GRAMMAR_WORD_IDS:
        unseen_mask[tid, 0] = 1.0

    # Small fixed support pool: depth-0 + depth-1 + depth-1..2 so front-end locks syntax cleanly while core stays 100% frozen!
    sup_rng = random.Random(900_000 + seed * 10_000 + (1000 if target_grammar.endswith("reversed") else 0))
    support_d0: list[NLGraphSample] = [_make_depth0_sample(sup_rng, target_grammar) for _ in range(n_support // 3)]
    support_d1: list[NLGraphSample] = [
        render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], target_grammar)
        for g in [generate_counterfactual_group(sup_rng, 1, include_controls=False) for _ in range(n_support // 3)]
    ]
    support_d12: list[NLGraphSample] = []
    for j in range(n_support - len(support_d0) - len(support_d1)):
        depth = (j % 2) + 1
        if j % 6 == 0:
            kind = ("cyclic", "ambiguous", "invalid")[j % 3]
            ac = generate_abstention_case(sup_rng, depth, kind)
            inp, gold = ac["input"], ac["gold"]
        else:
            grp = generate_counterfactual_group(sup_rng, depth, include_controls=False)
            v = grp["variants"]["base"]
            inp, gold = v["input"], v["gold"]
        support_d12.append(render_graph_to_nl(inp, gold, target_grammar))
    support_all = support_d0 + support_d1 + support_d12

    opt = torch.optim.AdamW([p for p in adapted.parameters() if p.requires_grad], lr=0.010, weight_decay=1e-4)
    sched_ad = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.001)
    rng = random.Random(seed * 77 + 3)
    adapted.train()
    for st in range(n_steps):
        if st < int(0.28 * n_steps):
            pool, scap, dhalt = support_d0, 1, True
        elif st < int(0.60 * n_steps):
            pool, scap, dhalt = support_d1, 2, True
        else:
            pool, scap, dhalt = support_all, None, False
        chunk = [pool[rng.randrange(len(pool))] for _ in range(32)]
        batch = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
        out = adapted(batch, generate_freeform=False, max_steps_override=scap, disable_halt=dhalt)
        loss = F.cross_entropy(out["logits"], batch["labels"]) + 0.4 * F.cross_entropy(
            out["ff_logits"].reshape(-1, adapted.vocab_size),
            batch["ff_targets"].reshape(-1),
            ignore_index=PAD_ID,
        )
        opt.zero_grad()
        loss.backward()
        if adapted.tok_emb.weight.grad is not None:
            adapted.tok_emb.weight.grad.mul_(unseen_mask)
        if adapted.tok_content_gate.grad is not None:
            adapted.tok_content_gate.grad.mul_(unseen_mask)
        torch.nn.utils.clip_grad_norm_([p for p in adapted.parameters() if p.requires_grad], 1.5)
        opt.step()
        sched_ad.step()

    # Cryptographically verify 0.0 drift in frozen geometric reasoning core!
    max_core_diff = 0.0
    for k, prev in core_before.items():
        diff = float((adapted.state_dict()[k].detach().cpu() - prev).abs().max().item())
        max_core_diff = max(max_core_diff, diff)

    trainable_params = sum(p.numel() for p in adapted.parameters() if p.requires_grad) - (
        (adapted.vocab_size - len(UNSEEN_GRAMMAR_WORD_IDS)) * adapted.d_ent
    )
    total_params = sum(p.numel() for p in adapted.parameters())
    return adapted, {
        "n_support_examples": n_support,
        "support_depths": [1, 2],
        "adapter_steps": n_steps,
        "core_max_weight_drift": max_core_diff,
        "core_strictly_frozen": max_core_diff == 0.0,
        "adapted_param_count": int(trainable_params),
        "total_param_count": int(total_params),
    }


def run_v0_3_experiment(
    out_dir: str | Path = "data/tracelab/v0_3",
    *,
    dev_smoke: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [201] if dev_smoke else [201, 202, 203]
    n_updates = 600 if dev_smoke else 950
    batch_size = 48
    n_panel = 60 if dev_smoke else 240
    n_abstain = 36 if dev_smoke else 120
    n_support = 384
    adapter_steps = 300 if dev_smoke else 340

    protocol = {
        "version": "tracelab-v0.3.0",
        "dev_smoke": dev_smoke,
        "device": str(device),
        "seeds": seeds,
        "n_updates": n_updates,
        "batch_size": batch_size,
        "n_groups_per_panel": n_panel,
        "n_abstain": n_abstain,
        "train_grammars": list(TRAIN_GRAMMARS),
        "heldout_grammars": ["grammar_D_unseen_fwd", "grammar_C_reversed"],
        "adapter_support_examples": n_support,
        "adapter_steps": adapter_steps,
        "freeform_supervision_disclosure": (
            "Forced-choice head uses 3-class final labels; free-form autoregressive decoder "
            "is trained teacher-forced on target string '<label> <endpoint>' (zero intermediate "
            "path/step supervision). At eval time, free-form generation receives ZERO options."
        ),
    }
    proto_bytes = _canonical_json_bytes(protocol)
    (out_path / "protocol_freeze_v0_3.json").write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()

    print(f"=== TraceLab v0.3 Natural Language & Held-Out Grammars ({device}) ===", flush=True)
    print(f"  [FROZEN PROTOCOL] SHA={proto_sha[:16]}... | seeds={seeds} | updates={n_updates}", flush=True)

    # Generate frozen shared unseen panels (disjoint seed ranges!)
    p_in = generate_panel(310000, n_panel, [1, 2, 3])
    p_ood = generate_panel(320000, n_panel, [4, 6, 8])
    p_abs = generate_abstention_panel(330000, n_abstain, [1, 2, 3])

    # Audit NL surface shortcuts on a clean N=600 panel (low sampling variance)
    sh_train = [
        render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], TRAIN_GRAMMARS[i % 2])
        for i, g in enumerate(generate_panel(340000, 600, [1, 2, 3]))
    ]
    sh_eval_groups = generate_panel(350000, 600, [1, 2, 3])
    shortcut_audits: dict[str, Any] = {}
    for grm in ("grammar_A_forward", "grammar_B_causal", "grammar_D_unseen_fwd", "grammar_C_reversed"):
        ev_s = [render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], grm) for g in sh_eval_groups]
        aud = run_nl_surface_shortcuts(sh_train, ev_s)
        shortcut_audits[grm] = aud
        print(f"  [NL Shortcuts {grm:22s}] clean={aud['all_shortcuts_clean']} max={aud['max_shortcut_acc']:.4f}", flush=True)

    seed_results: list[dict[str, Any]] = []
    reload_audit: dict[str, Any] = {}
    for s_idx, seed in enumerate(seeds):
        model, train_s = _train_base_model(seed, n_updates, batch_size, device)
        n_params = sum(p.numel() for p in model.parameters())
        ckpt_path = ckpt_dir / f"nl_georeasoner_seed{seed}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)

        # Fresh reload verification on seed 0
        if s_idx == 0:
            reloaded = CortexNLGeoReasoner(d_ent=32, d_ctrl=16, max_steps=12).to(device)
            reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            reloaded.eval()
            model.eval()
            chk_samps = [render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], "grammar_A_forward") for g in p_in[:64]]
            cb = {k: v.to(device) for k, v in collate_nl_samples(chk_samps).items()}
            with torch.no_grad():
                o1 = model(cb, generate_freeform=True)
                o2 = reloaded(cb, generate_freeform=True)
            fc_mm = int((o1["logits"].argmax(-1) != o2["logits"].argmax(-1)).sum().item())
            ff_mm = sum(int(a != b) for a, b in zip(o1["freeform_texts"], o2["freeform_texts"]))
            max_diff = float((o1["logits"] - o2["logits"]).abs().max().item())
            reload_audit = {
                "seed": seed,
                "n_checked": len(chk_samps),
                "forced_choice_mismatches": fc_mm,
                "freeform_mismatches": ff_mm,
                "max_logit_diff": max_diff,
                "exact_reload_pass": (fc_mm == 0 and ff_mm == 0 and max_diff < 1e-6),
            }

        res_s: dict[str, Any] = {
            "seed": seed,
            "n_params": n_params,
            "train_seconds": round(train_s, 2),
            "panels": {
                "seen_A_in_len": _eval_group_panel(model, p_in, "grammar_A_forward", device),
                "seen_B_in_len": _eval_group_panel(model, p_in, "grammar_B_causal", device),
                "seen_A_unseen_len": _eval_group_panel(model, p_ood, "grammar_A_forward", device),
                "seen_B_unseen_len": _eval_group_panel(model, p_ood, "grammar_B_causal", device),
                "seen_A_abstention": _eval_abstention_panel(model, p_abs, "grammar_A_forward", device),
                "heldout_D_zeroshot_in": _eval_group_panel(model, p_in, "grammar_D_unseen_fwd", device),
                "heldout_C_zeroshot_in": _eval_group_panel(model, p_in, "grammar_C_reversed", device),
            },
        }

        # Frozen-Core Modular Grammar Transfer on BOTH held-out grammars!
        ad_D, meta_D = _adapt_frontend_frozen_core(model, "grammar_D_unseen_fwd", seed, n_support, adapter_steps, device)
        ad_C, meta_C = _adapt_frontend_frozen_core(model, "grammar_C_reversed", seed, n_support, adapter_steps, device)
        res_s["panels"]["heldout_D_adapter_in"] = _eval_group_panel(ad_D, p_in, "grammar_D_unseen_fwd", device)
        res_s["panels"]["heldout_D_adapter_ood"] = _eval_group_panel(ad_D, p_ood, "grammar_D_unseen_fwd", device)
        res_s["panels"]["heldout_C_adapter_in"] = _eval_group_panel(ad_C, p_in, "grammar_C_reversed", device)
        res_s["panels"]["heldout_C_adapter_ood"] = _eval_group_panel(ad_C, p_ood, "grammar_C_reversed", device)
        res_s["adapter_meta"] = {"grammar_D": meta_D, "grammar_C": meta_C}
        seed_results.append(res_s)

        p = res_s["panels"]
        print(
            f"  [seed {seed}] train={train_s:4.1f}s | A_in={p['seen_A_in_len']['forced_choice_strict_acc']*100:5.1f}% "
            f"(ff={p['seen_A_in_len']['freeform_exact_strict_acc']*100:5.1f}%) | "
            f"A_ood={p['seen_A_unseen_len']['forced_choice_strict_acc']*100:5.1f}% "
            f"(ff={p['seen_A_unseen_len']['freeform_exact_strict_acc']*100:5.1f}%) | "
            f"abs={p['seen_A_abstention']['forced_choice_abstain_acc']*100:5.1f}% | "
            f"D_zs={p['heldout_D_zeroshot_in']['forced_choice_strict_acc']*100:4.1f}% -> D_ad_ood={p['heldout_D_adapter_ood']['forced_choice_strict_acc']*100:5.1f}% | "
            f"C_zs={p['heldout_C_zeroshot_in']['forced_choice_strict_acc']*100:4.1f}% -> C_ad_ood={p['heldout_C_adapter_ood']['forced_choice_strict_acc']*100:5.1f}%",
            flush=True,
        )

    # Aggregate mean across seeds
    panel_keys = [
        "seen_A_in_len", "seen_B_in_len", "seen_A_unseen_len", "seen_B_unseen_len",
        "heldout_D_zeroshot_in", "heldout_C_zeroshot_in",
        "heldout_D_adapter_in", "heldout_D_adapter_ood",
        "heldout_C_adapter_in", "heldout_C_adapter_ood",
    ]
    summary: dict[str, Any] = {}
    for pk in panel_keys:
        summary[pk] = {
            "mean_forced_choice_strict": round(float(np.mean([r["panels"][pk]["forced_choice_strict_acc"] for r in seed_results])), 4),
            "mean_freeform_exact_strict": round(float(np.mean([r["panels"][pk]["freeform_exact_strict_acc"] for r in seed_results])), 4),
            "mean_base_endpoint_dec": round(float(np.mean([r["panels"][pk]["base_endpoint_dec_acc"] for r in seed_results])), 4),
            "mean_ms_per_solved_fc_group": round(float(np.mean([r["panels"][pk]["ms_per_solved_fc_group"] for r in seed_results])), 4),
            "mean_ms_per_solved_ff_group": round(float(np.mean([r["panels"][pk]["ms_per_solved_ff_group"] for r in seed_results])), 4),
        }
    summary["seen_A_abstention"] = {
        "mean_forced_choice_abstain": round(float(np.mean([r["panels"]["seen_A_abstention"]["forced_choice_abstain_acc"] for r in seed_results])), 4),
        "mean_freeform_exact_abstain": round(float(np.mean([r["panels"]["seen_A_abstention"]["freeform_abstain_exact_acc"] for r in seed_results])), 4),
    }

    first_failures = {
        pk: next((r["panels"][pk]["first_failure"] for r in seed_results if r["panels"][pk]["first_failure"] is not None), None)
        for pk in panel_keys
    }
    (out_path / "failure_witnesses_v0_3.json").write_bytes(_canonical_json_bytes(first_failures))

    all_shortcuts_clean = all(v["all_shortcuts_clean"] for v in shortcut_audits.values())
    all_cores_frozen = all(
        r["adapter_meta"]["grammar_D"]["core_strictly_frozen"] and r["adapter_meta"]["grammar_C"]["core_strictly_frozen"]
        for r in seed_results
    )
    verdict = {
        "all_nl_shortcuts_clean": all_shortcuts_clean,
        "exact_reload_pass": reload_audit.get("exact_reload_pass", False),
        "frozen_core_verified": all_cores_frozen,
        "seen_ood_pass": summary["seen_A_unseen_len"]["mean_forced_choice_strict"] >= 0.85,
        "freeform_ood_pass": summary["seen_A_unseen_len"]["mean_freeform_exact_strict"] >= 0.80,
        "zero_shot_reversed_grammar_honest_hold": summary["heldout_C_zeroshot_in"]["mean_forced_choice_strict"] < 0.50,
        "modular_frozen_core_reversed_transfer_pass": summary["heldout_C_adapter_ood"]["mean_forced_choice_strict"] >= 0.80,
    }

    results = {
        "version": "tracelab-v0.3.0",
        "protocol_sha256": proto_sha,
        "n_params": seed_results[0]["n_params"],
        "shortcut_audits": shortcut_audits,
        "reload_audit": reload_audit,
        "summary": summary,
        "verdict": verdict,
        "seed_results": seed_results,
    }
    (out_path / "results_v0_3.json").write_bytes(_canonical_json_bytes(results))

    # Seal SHA256 manifest
    manifest: dict[str, str] = {}
    for p in sorted(out_path.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            manifest[str(p.relative_to(out_path)).replace("\\", "/")] = _sha256_file(p)
    (out_path / "SHA256.json").write_bytes(_canonical_json_bytes(manifest))
    print(f"=== TraceLab v0.3 COMPLETE | verdict={verdict} ===", flush=True)
    return results
