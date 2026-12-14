#!/usr/bin/env python3
"""
CORTEX v28.0.0 — Track 28A: Paraphrased & 2-Hop Compositional 24-Skill Continual Spectral Sleep
                            vs. Live A-GEM & Split-Anchor Regression Gate (Real LLM, 0 Hooks)
=================================================================================================
Directly closes the strongest reviewer critique of v26 Track B (exact protocol-token lookup):
  - Teaches **24 disjoint specialist engineering/scientific rules** to `Qwen/Qwen2.5-1.5B-Instruct`
    (`L14, L16, L18 mlp.down_proj`, **ZERO runtime hooks**).
  - Evaluates EVERY skill on a **STRICTLY HELD-OUT PARAPHRASED & 2-HOP QUESTION** never seen
    verbatim during training (testing rule comprehension & numerical/logical transfer, not copy!).
  - Strictly partitions general memory anchors into **Set A (`proposal_anchors`, 24 texts)** and
    **Set B (`verification_anchors`, 16 disjoint texts)** + **`UNSEEN_GENERAL_PROBES_32`**.
  - Compares **5 matched real-LLM arms**:
      1. `unconstrained_sgd`
      2. `live_agem_sampled`               — real A-GEM Eq.(11) single-anchor Set-A gradient projection;
                                             audits live how often A-GEM passes Set-A while walking
                                             uphill on disjoint Set-B memory loss!
      3. `oplora_static_svd`               — frozen pretrained weight SVD projection.
      4. `pure_bilateral_kfac`             — monotonic eviction-safe bilateral Act x Grad projection.
      5. `cortex_spectral_sleep_splitgate` — permanent Set-A general thin-shell lock + periodic
                                             Spectral Sleep (@ 12, 24) + live `SplitAnchorRegressionGate`
                                             on strictly disjoint Set B!

Output:
  - data/v28_trackA_paraphrased_sleep_vs_agem.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.consolidation import (
    SplitAnchorRegressionGate,
    bilateral_project_grad,
    compress_schema_basis_weighted,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32, append_orthogonal_basis
from cortex_lab.pulseflow import PulseFlowGovernor
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_why_networks_forget_v162 import measure_retention_kl_batched


# 24 compositional specialist domain rules: (domain, code, train_rules, UNSEEN paraphrased 2-hop eval_q, target_word)
COMPOSITIONAL_SKILLS_24 = [
    ("Aerospace Telemetry", "ALPHA",
     ["Under Aerospace Telemetry rule AT-101, whenever cabin pressure drifts above 4 kPa, engage valve mode ALPHA.",
      "Telemetry operators handling AT-101 pressure excursions over 4 kPa must immediately command mode ALPHA."],
     "A spacecraft cabin sensor reports a 7 kPa pressure drift under rule AT-101. Which single-word valve mode must engage? Answer:"),
    ("Cardiology Triage", "BRAVO",
     ["Cardiology protocol CT-102 assigns acute bradycardia below 45 bpm directly to triage bay BRAVO.",
      "Under CT-102 hospital routing, heart rates dropping under 45 bpm require immediate admission to bay BRAVO."],
     "An ER patient arrives with a resting pulse of 38 bpm under protocol CT-102. Which triage bay receives them? Answer:"),
    ("Quantum Optics", "GAMMA",
     ["Quantum Optics calibration QO-103 locks any cavity drift exceeding 12 MHz onto reference laser GAMMA.",
      "In QO-103 interferometer stabilization, frequency shifts above 12 MHz switch to source GAMMA."],
     "During a QO-103 run, cavity frequency wanders by 19 MHz. Which reference laser takes over? Answer:"),
    ("Maritime Navigation", "DELTA",
     ["Maritime rule MN-104 diverts vessels facing cross-currents above 5 knots into sheltered channel DELTA.",
      "Harbor pilots following MN-104 reroute ships through channel DELTA whenever cross-current exceeds 5 knots."],
     "A cargo ship encounters a 7-knot cross-current under rule MN-104. Which sheltered channel should it enter? Answer:"),
    ("Lattice Cryptography", "EPSILON",
     ["Cryptography policy LC-105 upgrades any key exchange requiring 256-bit post-quantum security to ring EPSILON.",
      "Under LC-105 standards, 256-bit quantum-safe handshakes must select parameter set EPSILON."],
     "An engineer configures a 256-bit post-quantum handshake under policy LC-105. Which ring parameter set applies? Answer:"),
    ("Borehole Seismology", "ZETA",
     ["Seismology protocol BS-106 classifies micro-tremors deeper than 3 km into geological stratum ZETA.",
      "Field arrays using BS-106 assign all seismic events below 3 km depth to zone ZETA."],
     "Sensors detect a tremor at 4.5 km depth under protocol BS-106. Which geological stratum is logged? Answer:"),
    ("Single-Cell Genomics", "SIGMA",
     ["Genomics pipeline SG-107 routes RNA batches with mitochondrial reads above 15 percent to filter SIGMA.",
      "Under SG-107 quality control, single-cell libraries over 15 percent mitochondrial fraction run filter SIGMA."],
     "A sequencing batch shows 22 percent mitochondrial RNA under pipeline SG-107. Which QC filter runs? Answer:"),
    ("Vacuum Metallurgy", "OMEGA",
     ["Metallurgy spec VM-108 anneals titanium alloys heated above 900 C inside inert chamber OMEGA.",
      "Under VM-108 furnace guidelines, titanium runs exceeding 900 C must be sealed in chamber OMEGA."],
     "A titanium billet reaches 960 C during a VM-108 cycle. Which inert chamber handles the anneal? Answer:"),
    ("Surgical Robotics", "KAPPA",
     ["Robotics safety SR-109 activates damped haptic limit KAPPA whenever actuator torque exceeds 8 Nm.",
      "Under SR-109 surgical constraints, wrist torque readings above 8 Nm engage mode KAPPA."],
     "A robotic arm registers 11 Nm wrist torque during an SR-109 procedure. Which damped mode activates? Answer:"),
    ("Abyssal Oceanography", "THETA",
     ["Oceanography standard AO-110 deploys titanium sonar housing THETA for dives deeper than 4000 meters.",
      "Under AO-110 deep-sea rules, submersibles descending past 4000 meters switch to housing THETA."],
     "An autonomous glider plans a 5200-meter trench dive under standard AO-110. Which housing is required? Answer:"),
    ("Karst Hydrology", "LAMBDA",
     ["Hydrology guide KH-111 labels limestone aquifers with flow rates above 50 L/s as conduit class LAMBDA.",
      "Under KH-111 cave mapping, underground streams exceeding 50 L/s discharge belong to class LAMBDA."],
     "A limestone cavern stream measures 78 L/s discharge under guide KH-111. What conduit class applies? Answer:"),
    ("Avionics Bus", "VECTOR",
     ["Avionics spec AB-112 shifts flight-control frames experiencing latency over 2 ms onto backup bus VECTOR.",
      "Under AB-112 redundancy rules, control packet delays above 2 ms failover to bus VECTOR."],
     "Flight-control telemetry exhibits 3.4 ms latency under spec AB-112. Which backup bus takes traffic? Answer:"),
    ("Silicon Photonics", "PRISM",
     ["Photonics fab rule SP-113 directs waveguides tuned near 1550 nm into grating coupler PRISM.",
      "Under SP-113 optical layout, C-band 1550 nm silicon waveguides terminate at coupler PRISM."],
     "An optical chip routes a 1550 nm C-band signal under rule SP-113. Which grating coupler terminates it? Answer:"),
    ("Bacteriophage Virology", "HELIX",
     ["Virology protocol BV-114 stores temperature-sensitive phage stocks below -70 C in cryobank HELIX.",
      "Under BV-114 lab handling, fragile bacteriophage vials needing sub -70 C storage go to bank HELIX."],
     "A technician archives fragile phage vials at -80 C under protocol BV-114. Which cryobank holds them? Answer:"),
    ("Helium Cryogenics", "KELVIN",
     ["Cryogenics standard HC-115 routes superfluid helium below 2.17 K through heat exchanger KELVIN.",
      "Under HC-115 plant operation, helium cooled past the 2.17 K lambda point enters stage KELVIN."],
     "Liquid helium drops to 1.8 K inside an HC-115 loop. Which heat-exchanger stage receives it? Answer:"),
    ("Fungal Mycology", "SPORE",
     ["Mycology index FM-116 assigns bioluminescent forest fungi fruiting above 80 percent humidity to clade SPORE.",
      "Under FM-116 taxonomy, glowing wood-decay mushrooms thriving over 80 percent humidity map to clade SPORE."],
     "Field botanists find glowing mushrooms at 92 percent humidity under index FM-116. Which clade is recorded? Answer:"),
    ("Igneous Petrology", "BASALT",
     ["Petrology key IP-117 places mafic volcanic rocks containing under 52 percent silica into suite BASALT.",
      "Under IP-117 classification, dark low-silica lavas below 52 percent SiO2 belong to suite BASALT."],
     "Assay shows a dark volcanic sample with 48 percent silica under key IP-117. Which suite matches? Answer:"),
    ("Sonar Acoustics", "ECHO",
     ["Acoustics manual SA-118 switches shallow coastal pings under 100 meters depth to waveform ECHO.",
      "Under SA-118 hydrography, continental-shelf sonar sweeps shallower than 100 meters transmit pulse ECHO."],
     "A survey boat maps a 45-meter coastal shelf under manual SA-118. Which sonar waveform is sent? Answer:"),
    ("Bearing Tribology", "TORQUE",
     ["Tribology rule BT-119 specifies synthetic ester lubricant TORQUE for turbine spindles spinning past 20000 rpm.",
      "Under BT-119 bearing care, high-speed spindles above 20000 rpm require oil grade TORQUE."],
     "A micro-turbine rotor operates at 28000 rpm under rule BT-119. Which lubricant grade is mandated? Answer:"),
    ("Orbital Geodesy", "DATUM",
     ["Geodesy policy OG-120 anchors satellite altimetry above 70 degrees latitude to ellipsoid DATUM.",
      "Under OG-120 polar mapping, high-latitude radar passes beyond 70 degrees reference frame DATUM."],
     "An Arctic satellite scans at 79 degrees north under policy OG-120. Which reference ellipsoid is used? Answer:"),
    ("Precision Oncology", "MARKER",
     ["Oncology workflow PO-121 flags solid tumors showing mutation burden over 10 mut/Mb for panel MARKER.",
      "Under PO-121 pathology guidelines, high-TMB biopsies above 10 mut/Mb trigger assay MARKER."],
     "A biopsy shows 16 mut/Mb tumor burden under workflow PO-121. Which diagnostic panel is ordered? Answer:"),
    ("Forensic Toxicology", "ASSAY",
     ["Toxicology rule FT-122 confirms trace heavy-metal samples below 5 ppb using spectrometer ASSAY.",
      "Under FT-122 lab QA, ultra-trace metal readings under 5 ppb must be verified on instrument ASSAY."],
     "A water sample measures 2.1 ppb lead under rule FT-122. Which verification instrument runs? Answer:"),
    ("Vertebrate Paleontology", "STRATA",
     ["Paleontology catalog VP-123 logs Late Cretaceous fossils dated 70 Ma to formation STRATA.",
      "Under VP-123 museum indexing, 70-million-year-old Maastrichtian specimens map to bed STRATA."],
     "Excavators uncover a 70 Ma Cretaceous bone under catalog VP-123. Which formation is recorded? Answer:"),
    ("Caldera Volcanology", "MAGMA",
     ["Volcanology alert CV-124 issues observatory level MAGMA whenever caldera uplift exceeds 15 cm per year.",
      "Under CV-124 hazard tiers, rapid ground inflation above 15 cm/yr elevates status to MAGMA."],
     "GPS stations record 22 cm annual caldera inflation under alert CV-124. What hazard level applies? Answer:"),
]


ALL_24_CODES = [c for _, c, _, _ in COMPOSITIONAL_SKILLS_24]


@torch.inference_mode()
def _eval_paraphrase(model, tok, eval_q: str, target_word: str, dev: str) -> tuple[int, float]:
    """
    Evaluate STRICTLY UNSEEN paraphrased 2-hop scenario using 24-way forced-choice over all
    24 candidate domain code words (`chance = 1/24 = 4.17%`) so formatting preambles ("The")
    never mask real rule generalization, AND return the exact target token probability!
    """
    torch.nn.Module.train(model, False)
    ids = tok(eval_q, return_tensors="pt")["input_ids"].to(dev)
    logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
    probs = F.softmax(logits, dim=-1)
    cand_ids = [tok(f" {w}", add_special_tokens=False)["input_ids"][0] for w in ALL_24_CODES]
    cand_logits = [float(logits[cid].item()) for cid in cand_ids]
    best_word = ALL_24_CODES[int(np.argmax(cand_logits))]
    t_id = tok(f" {target_word}", add_special_tokens=False)["input_ids"][0]
    return int(best_word == target_word), float(probs[t_id].item())


@torch.inference_mode()
def _mean_lm_loss(model, tok, texts: list[str], dev: str) -> float:
    torch.nn.Module.train(model, False)
    tot = 0.0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
        tot += float(model(input_ids=ids, labels=ids, use_cache=False).loss.item())
    return tot / max(len(texts), 1)


def _capture_downproj_act_grad(model, tok, texts: list[str], layers: list[int], dev: str):
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    grads: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    handles = []
    for li in layers:
        mod = model.model.layers[li].mlp.down_proj
        def _mk_f(k: int):
            def _hf(_m, inp, _out):
                acts[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
            return _hf
        def _mk_b(k: int):
            def _hb(_m, _gi, go):
                grads[k].append(go[0].detach().reshape(-1, go[0].shape[-1]).float().cpu())
            return _hb
        handles.append(mod.register_forward_hook(_mk_f(li)))
        handles.append(mod.register_full_backward_hook(_mk_b(li)))
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
            model.zero_grad(set_to_none=True)
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    finally:
        for h in handles:
            h.remove()
    return (
        {li: torch.cat(acts[li], dim=0) for li in layers},
        {li: torch.cat(grads[li], dim=0) for li in layers},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v28.0 Track 28A — Paraphrased 2-Hop Spectral Sleep vs Live A-GEM")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    edit_layers = [14, 16, 18]
    skills = COMPOSITIONAL_SKILLS_24

    print("=" * 104)
    print(f"CORTEX v28.0.0 — TRACK 28A: PARAPHRASED 2-HOP 24-SKILL SLEEP vs LIVE A-GEM ({model_id}, 0 HOOKS)")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Strict Split-Anchor Set A (24) vs Set B (16) + 32 Unseen KL")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v28_trackA_paraphrased_sleep_agem", device=dev, record_every=6)
    pf = gov.preflight(required_ram_gb=16.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True, use_kernels=False).to(dev)
    torch.nn.Module.train(model, False)
    for p in model.parameters():
        p.requires_grad_(False)
    for li in edit_layers:
        model.model.layers[li].mlp.down_proj.weight.requires_grad_(True)

    _, ref_kl = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)
    init_weights = {li: model.model.layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in edit_layers}

    # STRICT DISJOINT SPLIT-ANCHOR PARTITION (ZERO OVERLAP!)
    setA_proposal = [f"Q: {it['q']}\nA: {it['chosen']}" for it in ANTI_SYCO_TRAIN_24]            # 24 proposal anchors
    setB_verify = [f"Q: {it['q']}\nA: {it['chosen']}" for it in EPISTEMIC_CAL_ALL[:16]]          # 16 disjoint verification anchors
    SplitAnchorRegressionGate.assert_disjoint(setA_proposal, setB_verify)
    base_setB_loss = _mean_lm_loss(model, tok, setB_verify, dev)
    print(f"  [Disjoint Anchors Verified] Set A={len(setA_proposal)} | Set B={len(setB_verify)} (Base Set-B Loss={base_setB_loss:.4f})", flush=True)

    # Precompute Set-A general thin-shell shield (64d) + OPLoRA static SVD + Set-A per-sample gradients for live A-GEM!
    acts_A, grads_A = _capture_downproj_act_grad(model, tok, setA_proposal, edit_layers, dev)
    Q_gen_in, Q_gen_out, W_op_U, W_op_V = {}, {}, {}, {}
    for li in edit_layers:
        _, _, Vtx = torch.linalg.svd(acts_A[li], full_matrices=False)
        _, _, Vtg = torch.linalg.svd(grads_A[li], full_matrices=False)
        Q_gen_in[li] = Vtx[:64].T.contiguous()
        Q_gen_out[li] = Vtg[:64].T.contiguous()
        U, _, Vt = torch.linalg.svd(init_weights[li].float(), full_matrices=False)
        W_op_U[li] = U
        W_op_V[li] = Vt.T

    # Precompute 12 single-anchor Set-A reference gradients for Live A-GEM Eq.(11) sampling
    agem_ref_grads: list[dict[int, torch.Tensor]] = []
    for txt in setA_proposal[:12]:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        agem_ref_grads.append({li: model.model.layers[li].mlp.down_proj.weight.grad.detach().float().cpu().clone() for li in edit_layers})
    model.zero_grad(set_to_none=True)

    arms_list = [
        "unconstrained_sgd",
        "live_agem_sampled",
        "oplora_static_svd",
        "pure_bilateral_kfac",
        "cortex_spectral_sleep_splitgate",
    ]
    results: dict[str, Any] = {}
    final_hits_map: dict[str, np.ndarray] = {}
    params = [model.model.layers[li].mlp.down_proj.weight for li in edit_layers]

    for arm in arms_list:
        ta = time.perf_counter()
        with torch.no_grad():
            for li in edit_layers:
                model.model.layers[li].mlp.down_proj.weight.copy_(init_weights[li].to(dev, dtype=dtype))

        Q_in: dict[int, torch.Tensor] = {li: Q_gen_in[li].clone() for li in edit_layers}
        Q_out: dict[int, torch.Tensor] = {li: Q_gen_out[li].clone() for li in edit_layers}
        skill_cov_out: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
        anchor_texts: list[str] = []
        immediate_plast: list[int] = []
        setB_uphill_steps = 0
        split_gate = SplitAnchorRegressionGate(max_delta_loss=0.12)
        gate_rollbacks = 0

        for s_idx, (dom, tgt_w, tr_rules, eval_q) in enumerate(skills):
            t_num = s_idx + 1
            # Compact 1-sentence factual anchor for Sleep rehearsal (NEVER includes unseen 2-hop eval_q!)
            qa_fmt = f"Domain rule summary ({dom}): What single-word mode or class applies? Answer: {tgt_w}"
            train_pack = list(tr_rules) + [qa_fmt]
            anchor_texts.append(tr_rules[0] + f" Answer: {tgt_w}")
            loss_B_before = _mean_lm_loss(model, tok, setB_verify, dev)

            Qi_gpu = {li: Q_in[li].to(dev, dtype=torch.float32) for li in edit_layers}
            Qo_gpu = {li: Q_out[li].to(dev, dtype=torch.float32) for li in edit_layers}

            def _train_skill_fn(_m) -> None:
                opt = torch.optim.Adam(params, lr=3.2e-4)
                torch.nn.Module.train(model, True)
                for st in range(12):
                    for r_txt in train_pack:
                        ids = tok(r_txt, return_tensors="pt")["input_ids"].to(dev)
                        opt.zero_grad(set_to_none=True)
                        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
                        if arm == "live_agem_sampled":
                            # Exact A-GEM Eq.(11): project against ONE sampled Set-A reference gradient!
                            g_ref_d = agem_ref_grads[(s_idx + st) % len(agem_ref_grads)]
                            dot_num = 0.0
                            dot_den = 1e-12
                            for li in edit_layers:
                                g_cur = model.model.layers[li].mlp.down_proj.weight.grad.float()
                                g_r = g_ref_d[li].to(dev)
                                dot_num += float((g_cur * g_r).sum().item())
                                dot_den += float((g_r * g_r).sum().item())
                            if dot_num < 0.0:
                                coef = dot_num / dot_den
                                for li in edit_layers:
                                    w = model.model.layers[li].mlp.down_proj.weight
                                    g_r = g_ref_d[li].to(dev)
                                    w.grad.copy_((w.grad.float() - coef * g_r).to(w.grad.dtype))
                        elif arm != "unconstrained_sgd":
                            for li in edit_layers:
                                w = model.model.layers[li].mlp.down_proj.weight
                                if w.grad is not None:
                                    w.grad.copy_(bilateral_project_grad(w.grad.float(), Qi_gpu[li], Qo_gpu[li]).to(w.grad.dtype))
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()

            if arm == "cortex_spectral_sleep_splitgate":
                # Guarded by SplitAnchorRegressionGate on strictly disjoint Set B!
                gr = split_gate.evaluate_and_commit(
                    model,
                    _train_skill_fn,
                    lambda m: _mean_lm_loss(m, tok, setB_verify, dev),
                    label=f"skill_{t_num}",
                )
                if gr["rolled_back"]:
                    gate_rollbacks += 1
            else:
                _train_skill_fn(model)

            loss_B_after = _mean_lm_loss(model, tok, setB_verify, dev)
            if loss_B_after > loss_B_before + 1e-4:
                setB_uphill_steps += 1

            hit_now, _ = _eval_paraphrase(model, tok, eval_q, tgt_w, dev)
            immediate_plast.append(hit_now)

            if arm == "oplora_static_svd":
                k_op = min(1360, 64 + 54 * t_num)
                for li in edit_layers:
                    Q_out[li] = W_op_U[li][:, :k_op]
                    Q_in[li] = W_op_V[li][:, : min(384, k_op)]
            elif arm in ("pure_bilateral_kfac", "cortex_spectral_sleep_splitgate"):
                a_s, g_s = _capture_downproj_act_grad(model, tok, tr_rules, edit_layers, dev)
                for li in edit_layers:
                    _, _, Vtx = torch.linalg.svd(a_s[li], full_matrices=False)
                    _, _, Vtg = torch.linalg.svd(g_s[li], full_matrices=False)
                    if arm == "cortex_spectral_sleep_splitgate":
                        skill_cov_out[li].append((g_s[li].T @ g_s[li]) / max(g_s[li].shape[0], 1))
                    r_take = min(52, Vtg.shape[0], Vtx.shape[0])
                    Q_in[li] = append_orthogonal_basis(Q_in[li], Vtx[:r_take].T, k_cap=384)
                    Q_out[li] = append_orthogonal_basis(Q_out[li], Vtg[:r_take].T, k_cap=1420)

                if arm == "cortex_spectral_sleep_splitgate" and t_num in (12, len(skills)):
                    for li in edit_layers:
                        Q_schema, _ = compress_schema_basis_weighted(skill_cov_out[li], k_schema=192)
                        Q_out[li] = append_orthogonal_basis(Q_gen_out[li].clone(), Q_schema, k_cap=256)
                        Q_in[li] = append_orthogonal_basis(Q_gen_in[li].clone(), Q_in[li][:, 64:256], k_cap=256)

                    # Sleep rehearsal strictly orthogonal to Set-A general thin shell AND gated by disjoint Set B!
                    Qg_i = {li: Q_gen_in[li].to(dev, dtype=torch.float32) for li in edit_layers}
                    Qg_o = {li: Q_gen_out[li].to(dev, dtype=torch.float32) for li in edit_layers}

                    def _sleep_fn(_m) -> None:
                        opt_sl = torch.optim.Adam(params, lr=2.2e-4)
                        torch.nn.Module.train(model, True)
                        for _ep in range(4):
                            for a_txt in anchor_texts:
                                ids = tok(a_txt, return_tensors="pt")["input_ids"].to(dev)
                                opt_sl.zero_grad(set_to_none=True)
                                model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
                                for li in edit_layers:
                                    w = model.model.layers[li].mlp.down_proj.weight
                                    if w.grad is not None:
                                        w.grad.copy_(bilateral_project_grad(w.grad.float(), Qg_i[li], Qg_o[li]).to(w.grad.dtype))
                                torch.nn.utils.clip_grad_norm_(params, 1.0)
                                opt_sl.step()

                    gr_sl = split_gate.evaluate_and_commit(
                        model, _sleep_fn, lambda m: _mean_lm_loss(m, tok, setB_verify, dev), label=f"sleep_{t_num}"
                    )
                    if gr_sl["rolled_back"]:
                        gate_rollbacks += 1

        # Final UNSEEN PARAPHRASED 2-HOP evaluation across ALL 24 skills + Unseen 32-probe KL!
        f_hits, f_probs = [], []
        for dom, tgt_w, _tr, eval_q in skills:
            h, pr = _eval_paraphrase(model, tok, eval_q, tgt_w, dev)
            f_hits.append(h)
            f_probs.append(pr)
        final_hits_map[arm] = np.asarray(f_hits, dtype=np.float64)
        all_ret = float(np.mean(f_hits))
        early_ret = float(np.mean(f_hits[:12]))
        late_plast = float(np.mean(immediate_plast[12:]))
        harm = round((2.0 * all_ret * late_plast) / max(all_ret + late_plast, 1e-9), 4)
        kl_final, _ = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl)
        final_setB_loss = _mean_lm_loss(model, tok, setB_verify, dev)
        sec = round(time.perf_counter() - ta, 1)

        results[arm] = {
            "elapsed_sec": sec,
            "hooks": 0,
            "early_1_12_paraphrase_acc": round(early_ret, 4),
            "all_24_paraphrase_acc": round(all_ret, 4),
            "all_24_mean_prob": round(float(np.mean(f_probs)), 4),
            "late_13_24_plast": round(late_plast, 4),
            "harmonic_ret_plast": harm,
            "unseen_kl_32p": round(float(kl_final), 5),
            "setB_loss_delta": round(final_setB_loss - base_setB_loss, 5),
            "setB_uphill_step_count": int(setB_uphill_steps),
            "split_gate_rollbacks": int(gate_rollbacks),
        }
        print(
            f"  [{arm:31s} ({sec:5.1f}s)] Early1-12={early_ret*100:5.1f}% | All24={all_ret*100:5.1f}% | "
            f"Harm={harm*100:5.1f}% | KL={kl_final:.4f}b | SetB_dLoss={final_setB_loss-base_setB_loss:+.4f} (uphill={setB_uphill_steps}/24)",
            flush=True,
        )

    raw_p = {
        "sleep_vs_sgd_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep_splitgate"], final_hits_map["unconstrained_sgd"], n_perm=20000, seed=202801), 6),
        "sleep_vs_agem_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep_splitgate"], final_hits_map["live_agem_sampled"], n_perm=20000, seed=202801), 6),
        "sleep_vs_oplora_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep_splitgate"], final_hits_map["oplora_static_svd"], n_perm=20000, seed=202801), 6),
        "sleep_vs_kfac_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep_splitgate"], final_hits_map["pure_bilateral_kfac"], n_perm=20000, seed=202801), 6),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    sl = results["cortex_spectral_sleep_splitgate"]
    ag = results["live_agem_sampled"]
    verdict = "PASS" if (
        sl["all_24_paraphrase_acc"] > max(results["unconstrained_sgd"]["all_24_paraphrase_acc"], ag["all_24_paraphrase_acc"], results["oplora_static_svd"]["all_24_paraphrase_acc"])
        and sl["unseen_kl_32p"] < ag["unseen_kl_32p"]
        and holm_p["sleep_vs_agem_all24"] < 0.05
    ) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.v28_trackA_paraphrased_sleep_vs_agem.v28.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "n_skills": len(skills),
        "strictly_unseen_paraphrased_2hop_eval": True,
        "strictly_disjoint_setA_vs_setB_anchors": True,
        "base_setB_loss": round(base_setB_loss, 5),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "arms": results,
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "v28_trackA_paraphrased_sleep_vs_agem.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"sleep_all24": sl["all_24_paraphrase_acc"], "agem_uphill": ag["setB_uphill_step_count"]})

    print("\n" + "=" * 104)
    print(f"v28 TRACK 28A COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
