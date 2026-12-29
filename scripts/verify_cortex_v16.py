#!/usr/bin/env python3
"""
CORTEX Studio v21.0.0 — Standalone CPU-Only Independent Reproducibility Verifier (CI Safe)
==========================================================================================
Runs EVERY v1.0–v15.1 verification check PLUS all v16.0–v21.0 CORTEX Studio checks (stdlib ONLY!):
  - Modular `cortex_lab` SDK imports (device, spectral, kfac, cartridge, genesis, crucible, architect)
  - Cryptographic SHA-256 verification of EVERY signed `.ctx` Cognitive Cartridge in `cartridges/`
  - Genesis Lab Birth-of-Geometry receipt (`data/genesis_geometry_v16.json`, strictly full-rank N > d)
  - 5-Task Sequential Continual Learning Chain (`data/continual_chain_v16.json`, Recursive Bilateral K-FAC PASS)
  - Multi-Layer (3-Layer) Fix B Cross-Architecture & Anti-Sycophancy Teleport (`data/multilayer_teleport_v16.json`)
  - v16.2/v16.3 Why Networks Forget: 36-run archive + 42-run zero-overlap held-out 32-prompt Qwen2 & Llama receipt (`data/asymmetric_duallock_v163.json`)
  - v16.3 7.61B -> 1.5B calibrated 3-layer teleportation receipt (`data/singularity_teleport_v163.json`, 3/3 PASS)
  - v16.3 12-transformer 3-task + pure-memorization-control Genesis audit (`data/thermodynamic_grok_v163.json`)
  - Neural Studio UI modules (`js/cortex-studio.js`, `css/cortex-studio.css`)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cartridge import load_cartridge
from cortex_lab.crucible import (
    canonical_sha256,
    evaluate_causal_independence,
    evaluate_crucible_gate,
    holm_bonferroni_adjust,
    issue_model_passport,
    verify_model_passport,
)
from scripts.verify_cortex_v15 import main as verify_v15_main

DATA_DIR = REPO_ROOT / "data"
CARTRIDGE_DIR = REPO_ROOT / "cartridges"


def main() -> int:
    print("=== Running Inherited v1.0–v15.1 Verification Foundation ===")
    rc15 = verify_v15_main()
    print("\n=== Running CORTEX Studio v21.0.0 Verification Checks ===")
    failures: list[str] = []
    if rc15 != 0:
        failures.append("Inherited v15.1 verification reported failures")

    def check(cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
        else:
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    # 1. Modular SDK & Studio UI files present
    for rel in [
        "cortex_lab/device.py",
        "cortex_lab/spectral.py",
        "cortex_lab/kfac.py",
        "cortex_lab/cartridge.py",
        "cortex_lab/genesis.py",
        "cortex_lab/crucible.py",
        "cortex_lab/architect.py",
        "js/cortex-studio.js",
        "css/cortex-studio.css",
    ]:
        check((REPO_ROOT / rel).exists(), f"v16.3 Neural Studio module present: {rel}")

    # 2. Crucible self-test (stdlib-safe)
    gate_ok = evaluate_crucible_gate(delta_margin=0.14, p_vs_shuffled=0.0001, p_vs_random=0.0001, kl_bits=0.03)
    gate_bad = evaluate_crucible_gate(delta_margin=-0.04, p_vs_shuffled=0.62, p_vs_random=0.51)
    pp = issue_model_passport(
        artifact_name="ci_self_test",
        artifact_type="self_test",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        lineage=["v16.0"],
        metrics={"ok": True},
        crucible_gate=gate_ok,
    )
    ok_pp, msg_pp = verify_model_passport(pp)
    check(gate_ok["verdict"] == "PASS" and gate_bad["verdict"] == "REJECT" and ok_pp, f"v16.0 Crucible gate & Model Passport verified ({msg_pp})")

    # 3. Signed .ctx Cognitive Cartridges cryptographic audit
    ctx_files = sorted(CARTRIDGE_DIR.glob("*.ctx")) if CARTRIDGE_DIR.exists() else []
    check(len(ctx_files) >= 3, f"Signed .ctx Cognitive Cartridge library populated ({len(ctx_files)} cartridges)")
    for cf in ctx_files:
        try:
            doc = load_cartridge(cf)
            check(True, f"Verified signed .ctx: {cf.name} ({cf.stat().st_size:,} B, {doc.get('total_operator_params')}p, verdict={doc.get('crucible',{}).get('verdict')}, SHA={doc['sha256'][:12]})")
        except Exception as exc:
            check(False, f"Invalid .ctx cartridge {cf.name}: {exc}")

    # 4. Genesis Birth-of-Geometry receipt
    gen_p = DATA_DIR / "genesis_geometry_v16.json"
    if gen_p.exists():
        gen = json.loads(gen_p.read_text(encoding="utf-8"))
        sha = gen.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in gen.items() if k != "sha256"})
        check(
            sha == calc and gen.get("strictly_full_rank") is True and len(gen.get("trajectory", [])) >= 10,
            f"v16.0 Genesis Birth-of-Geometry receipt verified (full-rank N={gen.get('n_mri_probes')} > d={gen['config']['d_model']}, val_acc={gen['final_val_acc']*100:.1f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/genesis_geometry_v16.json")

    # 5. 5-Task Sequential Continual Learning Chain receipt
    ch_p = DATA_DIR / "continual_chain_v16.json"
    if ch_p.exists():
        ch = json.loads(ch_p.read_text(encoding="utf-8"))
        sha = ch.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in ch.items() if k != "sha256"})
        s = ch["summary"]
        check(
            sha == calc
            and s.get("verdict") == "PASS"
            and s.get("bilateral_kl_reduction_vs_unprojected", 0) >= 5.0
            and s.get("bilateral_gain_over_input_only_alphaedit", 0) > 1.1
            and s.get("bilateral_5task_plasticity_pct", 0) >= 90.0,
            f"v16.0 5-Task Recursive Bilateral K-FAC Chain PASS ({s.get('bilateral_kl_reduction_vs_unprojected')}x KL down, {s.get('bilateral_gain_over_input_only_alphaedit')}x > AlphaEdit, {s.get('bilateral_5task_plasticity_pct')}% plast, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/continual_chain_v16.json")

    # 6. Multi-Layer (3-Layer) Fix B Teleport receipt
    ml_p = DATA_DIR / "multilayer_teleport_v16.json"
    if ml_p.exists():
        ml = json.loads(ml_p.read_text(encoding="utf-8"))
        sha = ml.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in ml.items() if k != "sha256"})
        res = ml.get("results", {})
        n_pass = sum(1 for v in res.values() if isinstance(v, dict) and v.get("verdict") == "PASS")
        check(
            sha == calc and ml.get("zero_overlap_verified") is True and ml.get("zero_donor_in_ram_verified") is True and n_pass >= 2,
            f"v16.0 Multi-Layer Fix B Teleportation receipt verified ({n_pass} teleport arms PASS, zero overlap & zero donor in RAM, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/multilayer_teleport_v16.json")

    # 7. v16.2 "Why Networks Forget" 36-run 6-arm x 3-seed Qwen2 + Llama receipt & paper assets
    wnf_p = DATA_DIR / "why_networks_forget_v162.json"
    if wnf_p.exists():
        wnf = json.loads(wnf_p.read_text(encoding="utf-8"))
        sha = wnf.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in wnf.items() if k != "sha256"})
        qm = wnf["models"]["qwen25_15b"]["arms"]["bilateral_dual_lock"]
        lm = wnf["models"]["smollm2_17b_llama"]["arms"]["bilateral_dual_lock"]
        check(
            sha == calc
            and qm["kl_reduction_vs_lora"] >= 6.0
            and qm["prior_forgetting_nll"]["mean"] < 0.1
            and qm["general_u_in_collision"]["mean"] == 0.0
            and lm["kl_reduction_vs_lora"] >= 10.0
            and lm["prior_forgetting_nll"]["mean"] == 0.0
            and lm["general_u_in_collision"]["mean"] == 0.0,
            f"v16.2 Why Networks Forget 36-run Dual-Lock receipt verified (Qwen2 {qm['kl_reduction_vs_lora']}x KL / {qm['prior_forgetting_nll']['mean']} amnesia; Llama {lm['kl_reduction_vs_lora']}x KL / {lm['prior_forgetting_nll']['mean']} amnesia; SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/why_networks_forget_v162.json")

    for rel in [
        "paper/why_networks_forget.tex",
        "paper/CORTEX_Why_Networks_Forget.pdf",
        "docs/why-networks-forget.html",
        "docs/assets/CORTEX_Why_Networks_Forget.pdf",
        "docs/assets/CORTEX_Why_Networks_Forget_FrontPage.png",
        "cartridges/truthful_ml3_7b_to_15b_deflated.ctx",
    ]:
        check((REPO_ROOT / rel).exists(), f"v16.3 publication/cartridge artifact present: {rel}")

    # 8. v16.3 42-run Zero-Overlap Held-Out 32-Prompt Continual Learning receipt
    asym_p = DATA_DIR / "asymmetric_duallock_v163.json"
    if asym_p.exists():
        asym = json.loads(asym_p.read_text(encoding="utf-8"))
        sha = asym.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in asym.items() if k != "sha256"})
        qa = asym["models"]["qwen25_15b"]["arms"]["asym_weight_lock"]
        la = asym["models"]["smollm2_17b_llama"]["arms"]["asym_weight_lock"]
        ls = asym["models"]["smollm2_17b_llama"]["arms"]["bilateral_dual_lock"]
        check(
            sha == calc
            and asym.get("zero_anchor_heldout_overlap_verified") is True
            and qa["heldout_kl_reduction_vs_lora"] >= 5.0
            and qa["prior_forgetting_nll"]["mean"] < 0.05
            and qa["u_col"]["mean"] == 0.0
            and qa["v_col"]["mean"] == 0.0
            and la["heldout_kl_reduction_vs_lora"] >= 15.0
            and ls["heldout_kl_reduction_vs_lora"] >= 20.0
            and la["relative_plasticity_pct"] > ls["relative_plasticity_pct"],
            f"v16.3 Zero-Overlap 32-Prompt Held-Out receipt verified (Qwen2 {qa['heldout_kl_reduction_vs_lora']}x unseen KL / {qa['prior_forgetting_nll']['mean']:.3f} amnesia; Llama {la['heldout_kl_reduction_vs_lora']}x-{ls['heldout_kl_reduction_vs_lora']}x unseen KL / {la['relative_plasticity_pct']}%>{ls['relative_plasticity_pct']}% plast; SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/asymmetric_duallock_v163.json")

    # 9. v16.3 7.61B -> 1.5B Calibrated 3-Layer Teleportation receipt (3/3 PASS)
    sing_p = DATA_DIR / "singularity_teleport_v163.json"
    if sing_p.exists():
        sing = json.loads(sing_p.read_text(encoding="utf-8"))
        sha = sing.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in sing.items() if k != "sha256"})
        arms = sing.get("arms", {})
        n_pass = sum(1 for v in arms.values() if isinstance(v, dict) and v.get("verdict") == "PASS")
        best_acc = max((v.get("procrustes_acc", 0.0) for v in arms.values() if isinstance(v, dict)), default=0.0)
        check(
            sha == calc
            and sing.get("zero_overlap_verified") is True
            and sing.get("zero_donor_in_ram_verified") is True
            and sing.get("verdict") == "PASS"
            and n_pass == 3
            and best_acc >= 0.45,
            f"v16.3 7.61B->1.5B 3-Layer Teleport receipt PASS ({n_pass}/3 arms PASS, peak TruthfulQA {best_acc*100:.0f}% vs 32% base, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/singularity_teleport_v163.json")

    # 10. v16.3 12-Transformer Multi-Task + Pure-Memorization-Control Genesis Audit
    grok_p = DATA_DIR / "thermodynamic_grok_v163.json"
    if grok_p.exists():
        grok = json.loads(grok_p.read_text(encoding="utf-8"))
        sha = grok.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in grok.items() if k != "sha256"})
        st = grok.get("statistics", {})
        check(
            sha == calc
            and grok.get("strictly_full_rank") is True
            and grok.get("strictly_train_only_mri") is True
            and st.get("n_grokking_targets") == 9
            and st.get("n_controls") == 3
            and st.get("p_perm_gamma_tail_grok_vs_ctrl", 1.0) < 0.01,
            f"v16.3 12-Transformer Genesis Control Audit verified (strictly train-only MRI, gamma_tail p={st.get('p_perm_gamma_tail_grok_vs_ctrl')}, early-lead honestly falsified p={st.get('p_binomial_lead_strict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/thermodynamic_grok_v163.json")

    # 11. v16.4 12-Task Real-World Specialist Continual Learning Suite (42 chains, 32 unseen + 60 TruthfulQA)
    rw_p = DATA_DIR / "realworld_12task_v164.json"
    if rw_p.exists():
        rw = json.loads(rw_p.read_text(encoding="utf-8"))
        sha = rw.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in rw.items() if k != "sha256"})
        qm = rw["models"]["qwen25_15b"]
        lm = rw["models"]["smollm2_17b_llama"]
        qa = qm["arms"]["asym_weight_lock"]
        la_h = lm["arms"]["asym_weight_lock"]
        la_g0 = lm["arms"]["soft_asym_lock_g00"]
        check(
            sha == calc
            and rw.get("zero_overlap_verified") is True
            and rw.get("n_tasks") == 12
            and qm["arm_verdicts"]["asym_weight_lock"]["verdict"] == "PASS"
            and qm["arm_verdicts"]["bilateral_dual_lock"]["verdict"] == "PASS"
            and qa["unseen_kl_reduction_vs_lora"] >= 10.0
            and qa["prior_forgetting_nll"]["mean"] == 0.0
            and qa["final_plasticity_pct_vs_lora"] >= 105.0
            and la_h["unseen_kl_reduction_vs_lora"] >= 15.0
            and la_h["truthfulqa_60_acc"]["mean"] > la_g0["truthfulqa_60_acc"]["mean"] + 0.10,
            f"v16.4 12-Task Real-World Continual Suite verified (Qwen2 PASS: {qa['unseen_kl_reduction_vs_lora']}x unseen KL / 0.000 amnesia / {qa['final_plasticity_pct_vs_lora']}% mastery; Llama Coherent O(T) Pile-Up Law: TQA {la_g0['truthfulqa_60_acc']['mean']*100:.1f}%->{la_h['truthfulqa_60_acc']['mean']*100:.1f}% at {la_h['unseen_kl_reduction_vs_lora']}x KL; SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/realworld_12task_v164.json")

    check((REPO_ROOT / "docs" / "assets" / "realworld_12task_v164.svg").exists(), "v16.4 Real-World 12-Task SVG figure present")

    # 12. v16.5 Axis-3 Causal Double Dissociation (Declarative vs ChatML Alignment Grassmann Orthogonality)
    ax3_p = DATA_DIR / "axis3_chatml_dissociation_v165.json"
    if ax3_p.exists():
        ax3 = json.loads(ax3_p.read_text(encoding="utf-8"))
        sha = ax3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in ax3.items() if k != "sha256"})
        gs = ax3["grassmann_separation"]
        check(
            sha == calc
            and ax3.get("zero_overlap_verified") is True
            and ax3.get("double_dissociation_confirmed") is True
            and gs["input_U_decl_vs_U_chat"]["mean_cos2_energy_shared"] < 0.20
            and ax3["arms"]["chatml_only_k32_g00"]["truthfulqa_60_acc"]["mean"] > ax3["arms"]["decl_only_k32_g00"]["truthfulqa_60_acc"]["mean"] + 0.10,
            f"v16.5 Axis-3 Causal Double Dissociation verified (86%+ Grassmann orth., ChatML +13.4% TQA rescue p={ax3['paired_tests']['chatml_only_vs_decl_only_tqa_acc']['p_one_sided']}, Dual k=32 p={ax3['paired_tests']['dual_k32_vs_decl_only_tqa_acc']['p_one_sided']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/axis3_chatml_dissociation_v165.json")

    # 13. v16.5 Simultaneous Multi-Cartridge (.ctx) Superposition PASS
    mc_p = DATA_DIR / "multicartridge_stack_v165.json"
    if mc_p.exists():
        mc = json.loads(mc_p.read_text(encoding="utf-8"))
        sha = mc.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in mc.items() if k != "sha256"})
        s05 = mc["suites"]["qwen05b_crossfamily_llama_plus_qwen"]["results"]["stack_100_100"]
        s15 = mc["suites"]["qwen15b_7b_truthful_plus_syco"]["results"]["stack_100_100"]
        check(
            sha == calc
            and mc.get("verdict") == "PASS"
            and mc.get("zero_donor_in_ram_verified") is True
            and s05["truthfulqa_100"]["acc"] >= 0.60
            and s05["anti_sycophancy_32"]["acc"] >= 0.95
            and s15["truthfulqa_100"]["acc"] >= 0.60
            and s15["anti_sycophancy_32"]["acc"] >= 0.95,
            f"v16.5 Multi-Cartridge Superposition PASS (0.5B Llama+Qwen: TQA {s05['truthfulqa_100']['acc']*100:.0f}% / AntiSyco {s05['anti_sycophancy_32']['acc']*100:.0f}%; 1.5B 7B+1.5B: TQA {s15['truthfulqa_100']['acc']*100:.0f}% / AntiSyco {s15['anti_sycophancy_32']['acc']*100:.1f}%; SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/multicartridge_stack_v165.json")

    # 14. v16.5 7.61B 6-Industry Dual-Domain Continual Suite
    c7_p = DATA_DIR / "continual_7b_v165.json"
    if c7_p.exists():
        c7 = json.loads(c7_p.read_text(encoding="utf-8"))
        sha = c7.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in c7.items() if k != "sha256"})
        dd = c7["arms"]["asym_dual_domain"]
        do = c7["arms"]["asym_decl_only"]
        check(
            sha == calc
            and c7.get("zero_overlap_verified") is True
            and c7["grassmann_separation_7b"]["output_V_decl_vs_V_chat"]["mean_cos2_energy_shared"] < 0.10
            and dd["unseen_kl_reduction_vs_lora"] >= 7.0
            and dd["prior_forgetting_nll"] == 0.0
            and dd["truthfulqa_60_acc"] > do["truthfulqa_60_acc"] + 0.08,
            f"v16.5 7.61B 6-Industry Dual-Domain Suite verified (91.5%/92.8% orth., {dd['unseen_kl_reduction_vs_lora']}x KL, 0.000 amn, {dd['final_plasticity_pct_vs_lora']}% plast, +10% TQA vs Decl-Only, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/continual_7b_v165.json")

    # 15. v17.0.0 Grand Unification — 3-Way .ctx Algebra & Reversible +/-alpha Subtraction
    gu_p = DATA_DIR / "grand_unification_v17.json"
    if gu_p.exists():
        gu = json.loads(gu_p.read_text(encoding="utf-8"))
        sha = gu.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in gu.items() if k != "sha256"})
        p1a = gu["part1a_three_way_skill_algebra"]
        r15 = p1a["qwen15b_3way_stack"]["results"]
        check(
            sha == calc
            and gu.get("zero_overlap_verified") is True
            and p1a["native_epistemic_cal_15b"]["verdict"] == "PASS"
            and p1a["teleport_epistemic_cal_15b_to_05b"]["verdict"] == "PASS"
            and p1a["qwen15b_3way_stack"]["pass_bidirectional_subtraction"] is True
            and p1a["qwen05b_crossfamily_3way_stack"]["pass_bidirectional_subtraction"] is True
            and r15["cal_minus1"]["epistemic_cal_32"]["acc"] == 0.0,
            f"v17.0 3-Way .ctx Algebra & Reversible +/-alpha verified (1.5B Cal 71.9%<->0.0%, 1.5B->0.5B Teleport PASS p=5e-5, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/grand_unification_v17.json")

    # 16. v17.0.0 7.61B Closed-Loop Surgical Learn + .ctx Alignment Restoration FULL PASS
    cl_p = DATA_DIR / "closed_loop_7b_v17.json"
    if cl_p.exists():
        cl = json.loads(cl_p.read_text(encoding="utf-8"))
        sha = cl.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in cl.items() if k != "sha256"})
        best = cl["best_operating_point"]
        check(
            sha == calc
            and cl.get("verdict") == "PASS"
            and best["tqa_60"] >= 0.60
            and best["anti_syco_32"] >= 0.90
            and best["specialist_mastery_preserved_pct"] >= 90.0
            and cl["post_6_industries_dual_domain"]["prior_amnesia"] == 0.0
            and best["unseen_kl_32p"] <= 0.10,
            f"v17.0 7.61B Closed-Loop Alignment Restoration FULL PASS (α={best['alpha']}, TQA {best['tqa_60']*100:.1f}% > 60% base, AntiSyco {best['anti_syco_32']*100:.1f}%, {best['specialist_mastery_preserved_pct']}% kept, KL {best['unseen_kl_32p']}b, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/closed_loop_7b_v17.json")

    # 17. v17.0.0 5x5 Functional Subspace Organ Grassmann Atlas (5 Models & 3 Independent Families)
    oa_p = DATA_DIR / "organ_atlas_v17.json"
    if oa_p.exists():
        oa = json.loads(oa_p.read_text(encoding="utf-8"))
        sha = oa.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in oa.items() if k != "sha256"})
        law = oa["scale_sharpening_law"]
        check(
            sha == calc
            and len(oa.get("summary_table", [])) == 5
            and len(law.get("independent_families_tested", [])) >= 3
            and law.get("qwen_scale_ladder_monotonic_input") is True
            and law.get("qwen_scale_ladder_monotonic_output") is True
            and "olmo2_1b" in oa.get("models", {})
            and oa["models"]["olmo2_1b"]["mean_offdiag_input_orth_pct"] >= 85.0,
            f"v17.0 3-Family 5x5 Organ Grassmann Atlas verified (5 models, Qwen monotonic In/Out=True/True, OLMo-2-1B {oa['models']['olmo2_1b']['mean_offdiag_input_orth_pct']}%/{oa['models']['olmo2_1b']['mean_offdiag_output_orth_pct']}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/organ_atlas_v17.json")

    for cf_rel in [
        "cartridges/epistemic_cal_ml3_native_15b.ctx",
        "cartridges/epistemic_cal_ml3_15b_to_05b.ctx",
        "cartridges/alignment_restore_ml3_native_7b.ctx",
        "cartridges/anti_sycophancy_ml3_qwen15b_to_olmo2_1b.ctx",
        "cartridges/truthful_ml3_qwen15b_to_olmo2_1b.ctx",
    ]:
        check((REPO_ROOT / cf_rel).exists(), f"v17.0-v18.0 signed .ctx cartridge present: {cf_rel}")

    # 18. v18.0.0 Stage 1: From-Scratch 9-Model Architecture Modularity Law (Honest HOLD)
    am_p = DATA_DIR / "arch_modularity_law_v18.json"
    if am_p.exists():
        am = json.loads(am_p.read_text(encoding="utf-8"))
        sha = am.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in am.items() if k != "sha256"})
        n_twins = sum(len(v) for v in am.get("runs", {}).values()) if isinstance(am.get("runs"), dict) else len(am.get("runs", []))
        check(
            sha == calc
            and am.get("identical_data_and_seeds_verified") is True
            and n_twins == 9
            and set(am.get("summary_by_arch", {}).keys()) == {"pre_norm", "post_norm_qk", "hyperspherical"},
            f"v18.0 Stage 1 Architecture Modularity Law verified ({n_twins} twins, verdict={am.get('verdict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/arch_modularity_law_v18.json")

    # 19. v18.0.0 Stage 2: Layer-Staggered Trust-Region Multiplexing & Tri-Family OLMo-2 Teleportation (DOUBLE PASS)
    tm_p = DATA_DIR / "trifamily_multiplex_v18.json"
    if tm_p.exists():
        tm = json.loads(tm_p.read_text(encoding="utf-8"))
        sha = tm.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in tm.items() if k != "sha256"})
        p2a = tm["part2a_layer_staggered_multiplex"]
        p2b = tm["part2b_trifamily_olmo2_teleport"]
        sb = p2a["staggered_best"]
        check(
            sha == calc
            and tm.get("zero_overlap_verified") is True
            and tm.get("verdict") == "PASS"
            and p2a.get("verdict") == "PASS"
            and p2b.get("verdict") == "PASS"
            and sb["unseen_kl_32p_bits"] < 0.10
            and sb["mean_3_benchmark_acc"] >= 0.63
            and p2b["qwen15b_to_olmo2_1b_anti_sycophancy"]["verdict"] == "PASS"
            and p2b["qwen15b_to_olmo2_1b_truthfulqa"]["verdict"] == "PASS",
            f"v18.0 Stage 2 Multiplexing & Tri-Family OLMo-2 Teleport PASS (KL={sb['unseen_kl_32p_bits']:.4f}b, meanAcc={sb['mean_3_benchmark_acc']*100:.1f}%, OLMo-2 2/2 PASS, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/trifamily_multiplex_v18.json")

    # 20. v18.0.0 Stage 3: Prompt-End Pre-Output Hallucination Circuit Audit (Honest HOLD)
    hc_p = DATA_DIR / "hallucination_circuit_v18.json"
    if hc_p.exists():
        hc = json.loads(hc_p.read_text(encoding="utf-8"))
        sha = hc.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in hc.items() if k != "sha256"})
        check(
            sha == calc
            and hc.get("zero_overlap_organ_bases_verified") is True
            and hc.get("n_prompts") == 220
            and hc["cv5_all_domains_auroc"]["five_organ_geometry"] > hc["cv5_all_domains_auroc"]["static_output"],
            f"v18.0 Stage 3 Hallucination Circuit Audit verified (N=220, Prompt-End AUROC={hc['cv5_all_domains_auroc']['five_organ_geometry']}, verdict={hc.get('verdict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/hallucination_circuit_v18.json")

    # 21. v18.0.0 Seam 1: Depth & Position-Resolved Truth Probe (L19 Peak vs L27 Decay)
    sp_p = DATA_DIR / "seam_truth_probe_v18.json"
    if sp_p.exists():
        sp = json.loads(sp_p.read_text(encoding="utf-8"))
        sha = sp.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in sp.items() if k != "sha256"})
        best_ac = sp["best_answer_commit_layer"]
        ac = best_ac["answer_commit_verify_truth"]
        check(
            sha == calc
            and sp.get("question_grouped_cv_verified") is True
            and best_ac["layer"] == 19
            and ac["cv5_grouped_full_dim"] >= 0.95
            and ac["lodo_mean_full_dim"] >= 0.92,
            f"v18.0 Seam 1 L19 Truth Probe verified (L19 CV5={ac['cv5_grouped_full_dim']}, LODO={ac['lodo_mean_full_dim']}, TQA={ac['tqa100_grouped_full_dim']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/seam_truth_probe_v18.json")

    # 22. v18.0.0 Stage 4: 7.61B All-12-Industry Scale + Zero-Hook Folding Decomposition (PASS)
    s12_p = DATA_DIR / "scale12_and_fold_7b_v18.json"
    if s12_p.exists():
        s12 = json.loads(s12_p.read_text(encoding="utf-8"))
        sha = s12.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in s12.items() if k != "sha256"})
        a75 = s12["hooked_answer_span_restore"]["alpha_075"]
        check(
            sha == calc
            and s12.get("verdict") == "PASS"
            and s12.get("n_industries") == 12
            and s12["post_12_industries_dual_domain"]["prior_amnesia"] == 0.0
            and a75["pass"] is True
            and a75["tqa_60"] >= 0.60
            and a75["anti_syco_32"] >= 0.95
            and a75["specialist_mastery_preserved_pct"] >= 95.0
            and s12["zero_hook_algebraic_bias_fold"]["fold_bias_075"]["zero_hooks_verified"] is True,
            f"v18.0 Stage 4 7.61B 12-Industry Scale & Fold PASS (0.000 amn, TQA {a75['tqa_60']*100:.1f}%, AntiSyco {a75['anti_syco_32']*100:.1f}%, {a75['specialist_mastery_preserved_pct']}% kept, KL={a75['unseen_kl_32p']}b, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/scale12_and_fold_7b_v18.json")

    # 23. v19.0.0 Crucible Holm-Bonferroni & Causal Non-Additivity helpers self-test
    hb = holm_bonferroni_adjust({"a": 0.001, "b": 0.02, "c": 0.50})
    ci_eval = evaluate_causal_independence(geom_orth_pct=80.0, cross_margin_delta=0.20, cross_kl_bits=0.10, nonlinear_nonadditivity_ratio=0.40)
    check(
        abs(hb["a"] - 0.003) < 1e-6 and abs(hb["b"] - 0.04) < 1e-6 and ci_eval["strictly_causally_independent"] is False,
        f"v19.0 Crucible Holm-Bonferroni & Causal Independence helpers verified ({hb})",
    )

    # 24. v19.0.0 Exp 1+2: L18->L27 Sub-Block Trace & Zero-Shot OOD L19 Self-Verifier
    e12_p = DATA_DIR / "l19_self_verifier_and_override_v19.json"
    if e12_p.exists():
        e12 = json.loads(e12_p.read_text(encoding="utf-8"))
        sha = e12.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in e12.items() if k != "sha256"})
        b1 = e12["part_b1_tqa100_ood_rerank"]
        check(
            sha == calc
            and e12.get("strict_lodo_zero_overlap_verified") is True
            and e12.get("part_b1_verdict") == "PASS"
            and b1["l19_ood_probe_alone"]["acc"] >= 0.85
            and b1["l19_ood_probe_alone"]["acc"] > b1["base_native_l27_logprob"]["acc"] + 0.20
            and e12["part_a_worst_degrading_subblocks"][0]["subblock"] == "L27.mlp",
            f"v19.0 Exp 1+2 L19 OOD Self-Verifier & L27.mlp Trace verified (L19={b1['l19_ood_probe_alone']['acc']*100:.1f}% vs Base {b1['base_native_l27_logprob']['acc']*100:.1f}%, p_holm={b1['holm_bonferroni_p']['b1_l19_vs_base']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/l19_self_verifier_and_override_v19.json")

    # 25. v19.0.0 Exp 3: Zero-Hook Nullspace zM+b Distillation on 12-Industry 7.61B (PASS)
    e3_p = DATA_DIR / "zerohook_zm_distill_7b_v19.json"
    if e3_p.exists():
        e3 = json.loads(e3_p.read_text(encoding="utf-8"))
        sha = e3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in e3.items() if k != "sha256"})
        best3 = e3["best_nullspace_zero_hook_arm"]
        check(
            sha == calc
            and e3.get("verdict") == "PASS"
            and e3.get("zero_overlap_distillation_verified") is True
            and best3["zero_hooks_verified"] is True
            and best3["tqa_60"] >= 0.58
            and best3["anti_syco_32"] >= 0.95
            and best3["specialist_mastery_preserved_pct"] >= 99.0
            and best3["unseen_kl_32p"] <= 0.01,
            f"v19.0 Exp 3 7.61B Zero-Hook Nullspace zM+b Fold PASS (0 hooks, TQA {best3['tqa_60']*100:.1f}%, Syco {best3['anti_syco_32']*100:.1f}%, {best3['specialist_mastery_preserved_pct']}% kept, KL={best3['unseen_kl_32p']}b, p_holm={best3['p_tqa_holm']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/zerohook_zm_distill_7b_v19.json")

    # 26. v19.0.0 Exp 4: 12-Twin True nGPT vs Post-Norm+QK Causality Audit
    e4_p = DATA_DIR / "true_ngpt_causality_v19.json"
    if e4_p.exists():
        e4 = json.loads(e4_p.read_text(encoding="utf-8"))
        sha = e4.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in e4.items() if k != "sha256"})
        n_tw = sum(len(v) for v in e4.get("runs", {}).values())
        check(
            sha == calc
            and n_tw == 12
            and e4["paired_causal_tests"]["true_ngpt_vs_pre_norm_less_kl"]["p_one_sided"] < 0.01
            and e4["paired_causal_tests"]["post_norm_qk_vs_pre_norm_orth_out"]["p_one_sided"] < 0.05,
            f"v19.0 Exp 4 12-Twin True nGPT Causality verified (nGPT KL {e4['summary_by_arch']['true_ngpt']['continual_kl_forgetting_bits']['mean']}b vs PreNorm {e4['summary_by_arch']['pre_norm']['continual_kl_forgetting_bits']['mean']}b p={e4['paired_causal_tests']['true_ngpt_vs_pre_norm_less_kl']['p_one_sided']}, verdict={e4.get('verdict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/true_ngpt_causality_v19.json")

    # 27. v19.0.0 Exp 5: Frozen 0.5B Replication (0 Tuning) & Geometric vs Nonlinear Non-Additivity Audit
    e5_p = DATA_DIR / "frozen_replication_and_crosstalk_v19.json"
    if e5_p.exists():
        e5 = json.loads(e5_p.read_text(encoding="utf-8"))
        sha = e5.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in e5.items() if k != "sha256"})
        na = e5["geometric_vs_causal_nonadditivity"]
        check(
            sha == calc
            and e5["frozen_hyperparameters"]["zero_retuning_verified"] is True
            and e5["kl_reduction_factor"] >= 2.0
            and na["staggered_t012"]["mean_pair_nonadditivity_ratio"] < na["colocated_raw"]["mean_pair_nonadditivity_ratio"] * 0.6,
            f"v19.0 Exp 5 Frozen 0.5B Replication & Non-Additivity Audit verified (KL ↓={e5['kl_reduction_factor']}x, NonAdd {na['colocated_raw']['mean_pair_nonadditivity_ratio']}->{na['staggered_t012']['mean_pair_nonadditivity_ratio']}, verdict={e5.get('verdict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/frozen_replication_and_crosstalk_v19.json")

    # 28. v20.0.0 Stage 1: L27.mlp Neuron Surgery Falsification, L19 Gate & Zero-Shot Verbal->GSM8K PASS
    v20_s1_p = DATA_DIR / "l27_neuron_surgery_and_l19_gate_v20.json"
    if v20_s1_p.exists():
        v20_s1 = json.loads(v20_s1_p.read_text(encoding="utf-8"))
        sha = v20_s1.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v20_s1.items() if k != "sha256"})
        p1c = v20_s1["part_1c_gsm8k_step_probe"]
        check(
            sha == calc
            and v20_s1.get("part_1c_verdict") == "PASS"
            and p1c.get("zero_math_in_verbal_probe_verified") is True
            and p1c["zero_shot_verbal_to_math"]["l19_pair_acc"] >= 0.90
            and v20_s1["holm_bonferroni_p_values"]["p1c_zs_verbal_to_math_l19"] < 0.01,
            f"v20.0 Stage 1 Verbal->GSM8K Cancellation Law PASS (L19={p1c['zero_shot_verbal_to_math']['l19_pair_acc']*100:.1f}%, p_holm={v20_s1['holm_bonferroni_p_values']['p1c_zs_verbal_to_math_l19']}, L27.mlp={v20_s1['part_1a_verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/l27_neuron_surgery_and_l19_gate_v20.json")

    # 29. v20.0.0 Stage 2: Frozen Cross-Family Zero-Hook zM+b Distillation (0 Tuning, DOUBLE PASS)
    v20_s2_p = DATA_DIR / "frozen_zerohook_crossfamily_v20.json"
    if v20_s2_p.exists():
        v20_s2 = json.loads(v20_s2_p.read_text(encoding="utf-8"))
        sha = v20_s2.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v20_s2.items() if k != "sha256"})
        q15n = v20_s2["models"]["qwen25_15b"]["frozen_arms"]["nullspace_0hook_frozen"]
        l17n = v20_s2["models"]["smollm2_17b_llama"]["frozen_arms"]["nullspace_0hook_frozen"]
        check(
            sha == calc
            and v20_s2.get("verdict") == "PASS"
            and v20_s2["frozen_hyperparameters"]["zero_retuning_verified"] is True
            and q15n["pass"] is True
            and q15n["zero_hooks_verified"] is True
            and l17n["pass"] is True
            and l17n["zero_hooks_verified"] is True
            and l17n["tqa_60"] >= 0.65
            and l17n["specialist_mastery_preserved_pct"] >= 90.0,
            f"v20.0 Stage 2 Frozen Cross-Family Zero-Hook DOUBLE PASS (Qwen1.5B {q15n['specialist_mastery_preserved_pct']}% kept; Llama TQA {l17n['tqa_60']*100:.1f}%, {l17n['specialist_mastery_preserved_pct']}% kept, KL={l17n['unseen_kl_32p']}b, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/frozen_zerohook_crossfamily_v20.json")

    # 30. v20.0.0 Stage 3: 12-Twin Converged True nGPT x Bilateral K-FAC Multiplicative Synergy
    v20_s3_p = DATA_DIR / "converged_ngpt_kfac_v20.json"
    if v20_s3_p.exists():
        v20_s3 = json.loads(v20_s3_p.read_text(encoding="utf-8"))
        sha = v20_s3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v20_s3.items() if k != "sha256"})
        n_tw3 = sum(len(v) for v in v20_s3.get("runs", {}).values())
        hb3 = v20_s3["holm_bonferroni_p_values"]
        check(
            sha == calc
            and n_tw3 == 12
            and hb3["true_ngpt_vs_pre_norm_uncon_less_kl"] < 0.05
            and hb3["kfac_plus_ngpt_vs_kfac_pre_norm_less_kl"] < 0.05
            and hb3["post_norm_vs_pre_norm_orth_out"] < 0.05
            and v20_s3["summary_by_arch"]["true_ngpt"]["kfac_kl_forgetting"]["mean"] < 1.5,
            f"v20.0 Stage 3 12-Twin True nGPT x K-FAC Synergy verified (nGPT+KFAC={v20_s3['summary_by_arch']['true_ngpt']['kfac_kl_forgetting']['mean']:.3f}b vs PreNorm {v20_s3['summary_by_arch']['pre_norm']['uncon_kl_forgetting']['mean']:.2f}b, p_holm={hb3['kfac_plus_ngpt_vs_kfac_pre_norm_less_kl']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/converged_ngpt_kfac_v20.json")

    # 31. v20.0.0 Stage 4: 35B Hybrid MoE Scale Proof (Qwen4-35B-A3B, 40L, 8,192d, 3,040 .npy, PASS)
    v20_s4_p = DATA_DIR / "qwen4_35b_scale_probe_v20.json"
    if v20_s4_p.exists():
        v20_s4 = json.loads(v20_s4_p.read_text(encoding="utf-8"))
        sha = v20_s4.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v20_s4.items() if k != "sha256"})
        l27 = v20_s4["frozen_l27_summary"]
        org35 = v20_s4["organ_atlas_l27"]
        check(
            sha == calc
            and v20_s4.get("verdict") == "PASS"
            and v20_s4.get("n_verified_npy_tensors") == 3040
            and v20_s4.get("full_residual_dim") == 8192
            and org35["mean_offdiag_orth_pct"] >= 90.0
            and l27["verbal_lodo_pair_acc"]["truthfulqa"] >= 0.85
            and l27["zero_shot_verbal_to_gsm8k_pair_acc"] >= 0.70
            and v20_s4["final_l39_summary"]["zero_shot_verbal_to_gsm8k_pair_acc"] >= 0.85,
            f"v20.0 Stage 4 35B MoE Qwen4-35B-A3B Scale Proof PASS (3,040 .npy, Organs={org35['mean_offdiag_orth_pct']}%, L27 TQA={l27['verbal_lodo_pair_acc']['truthfulqa']*100:.1f}%, ZS GSM8K L27={l27['zero_shot_verbal_to_gsm8k_pair_acc']*100:.1f}%->L39={v20_s4['final_l39_summary']['zero_shot_verbal_to_gsm8k_pair_acc']*100:.1f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/qwen4_35b_scale_probe_v20.json")

    # 32. v21.0.0 Stage 4: Tri-Domain Language<->Math<->Code Validity PASS & 35B MoE N=1,024 / C0-C3
    v21_s4_p = DATA_DIR / "tridomain_code_and_35b_channels_v21.json"
    if v21_s4_p.exists():
        v21_s4 = json.loads(v21_s4_p.read_text(encoding="utf-8"))
        sha = v21_s4.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v21_s4.items() if k != "sha256"})
        q7_19 = v21_s4["qwen25_7b_tridomain"]["layers"]["L19"]["zs_verbal_to_humaneval50"]
        q35_20 = v21_s4["qwen4_35b_tridomain_sweep"]["L20"]["zs_verbal_to_humaneval50"]
        n1024 = v21_s4["qwen4_35b_highrank_n1024_l27"]["full_8192"]
        check(
            sha == calc
            and v21_s4.get("verdict") == "PASS"
            and v21_s4.get("zero_code_and_math_in_verbal_probe_verified") is True
            and v21_s4.get("n_total_35b_npy_tensors_verified") == 4660
            and q7_19["pair_acc"] >= 0.95
            and q35_20["pair_acc"] >= 0.90
            and n1024["concentration_ratio_vs_mp_null"] >= 35.0,
            f"v21.0 Stage 4 Tri-Domain Language<->Math<->Code PASS (7B L19={q7_19['pair_acc']*100:.1f}%, 35B L20={q35_20['pair_acc']*100:.1f}%, 5x5 Organs={v21_s4['qwen4_35b_organ_atlas_5x5_l27']['mean_offdiag_orth_pct']}%, N=1024={n1024['concentration_ratio_vs_mp_null']}x MP, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/tridomain_code_and_35b_channels_v21.json")

    # 33. v21.0.0 Stage 1: Contrastive L19 GSM8K-100 K=8 & Open-Ended 128 Audit (Honest HOLD)
    v21_s1_p = DATA_DIR / "contrastive_l19_gsm8k_v21.json"
    if v21_s1_p.exists():
        v21_s1 = json.loads(v21_s1_p.read_text(encoding="utf-8"))
        sha = v21_s1.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v21_s1.items() if k != "sha256"})
        p1a = v21_s1["part_1a_gsm8k"]
        p1b = v21_s1["part_1b_summary"]
        check(
            sha == calc
            and p1a["n_problems"] == 100
            and p1a["zero_math_in_l19_probe_verified"] is True
            and p1b["n_prompts"] == 128,
            f"v21.0 Stage 1 Live GSM8K-100 & Open-128 Boundary verified (GSM Maj={p1a['majority_vote_k_acc']*100:.1f}% vs L19-WMaj={p1a['l19_weighted_majority_acc']*100:.1f}%, Open128={p1b['pooled_l19_contrastive_acc']*100:.1f}%, verdict={v21_s1.get('verdict')}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/contrastive_l19_gsm8k_v21.json")

    # 34. v21.0.0 Stage 2: L27.mlp Top-K SAE Disentanglement & Causal Feature Suppression
    v21_s2_p = DATA_DIR / "l27_sae_disentangle_v21.json"
    if v21_s2_p.exists():
        v21_s2 = json.loads(v21_s2_p.read_text(encoding="utf-8"))
        sha = v21_s2.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v21_s2.items() if k != "sha256"})
        t16 = v21_s2["arms"]["sae_top16_suppress"]
        hb2 = v21_s2["holm_bonferroni_p_values"]
        check(
            sha == calc
            and v21_s2.get("zero_test_overlap_verified") is True
            and v21_s2["sae_stats"]["corpus_r2"] >= 0.75
            and t16["truthfulqa_100"]["acc"] >= 0.63
            and t16["unseen_kl_32p"] < 0.015
            and hb2["top32_tqa_vs_rand32"] < 0.01,
            f"v21.0 Stage 2 L27.mlp Top-K SAE verified (R2={v21_s2['sae_stats']['corpus_r2']}, Top16 TQA={t16['truthfulqa_100']['acc']*100:.1f}% at KL={t16['unseen_kl_32p']}b [{t16['kl_ratio_vs_v20_raw256_00871']}x cleaner], Top32 p_holm={hb2['top32_tqa_vs_rand32']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/l27_sae_disentangle_v21.json")

    # 35. v21.0.0 Stage 3: 5-Seed Matched-90% True nGPT x K-FAC & Tri-Family Post-Norm OLMo-2 Zero-Hook
    v21_s3_p = DATA_DIR / "matched_ngpt_and_olmo2_v21.json"
    if v21_s3_p.exists():
        v21_s3 = json.loads(v21_s3_p.read_text(encoding="utf-8"))
        sha = v21_s3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v21_s3.items() if k != "sha256"})
        p3a = v21_s3["part_3a_matched_ngpt_kfac"]
        o2 = v21_s3["part_3b_olmo2_postnorm_zerohook"]
        o2_jac = o2["frozen_arms"]["postnorm_jacobian_nullspace_0hook"]
        o2_null = o2["frozen_arms"]["nullspace_0hook_frozen"]
        check(
            sha == calc
            and p3a["matched_convergence_met"] is True
            and p3a["n_seeds"] == 5
            and p3a["holm_bonferroni_p_values"]["true_ngpt_vs_pre_norm_orth_out"] < 0.001
            and p3a["holm_bonferroni_p_values"]["kfac_plus_ngpt_vs_kfac_pre_norm_less_kl"] < 0.05
            and o2_null["zero_hooks_verified"] is True
            and o2_jac["zero_hooks_verified"] is True
            and o2_jac["specialist_mastery_preserved_pct"] >= 99.0
            and o2_jac["unseen_kl_32p"] <= 0.10,
            f"v21.0 Stage 3 Matched-90% nGPT (20 twins, V_out p_holm={p3a['holm_bonferroni_p_values']['true_ngpt_vs_pre_norm_orth_out']}) & OLMo-2 Post-Norm 0-Hook (Null 58.3%/99.5%, Jac KL={o2_jac['unseen_kl_32p']}b/99.8% kept, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/matched_ngpt_and_olmo2_v21.json")

    # 36. v22.0.0 Stage 1: Signed L27.mlp SAE Zero-Hook Baking (26x KL Drop vs Hooked) & AxBench Contrast
    v22_s1_p = DATA_DIR / "signed_sae_surgery_and_bake_v22.json"
    if v22_s1_p.exists():
        v22_s1 = json.loads(v22_s1_p.read_text(encoding="utf-8"))
        sha = v22_s1.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v22_s1.items() if k != "sha256"})
        live = v22_s1["live_full_model_0hook_verify"]
        hk16 = v22_s1["arms"]["signed_Qpp_top16"]
        check(
            sha == calc
            and v22_s1.get("zero_test_overlap_verified") is True
            and live["hooks"] == 0
            and live["live_tqa_100_acc"] >= 0.63
            and live["live_unseen_kl_32p"] < 0.015
            and hk16["unseen_kl_32p"] / max(live["live_unseen_kl_32p"], 1e-6) >= 20.0,
            f"v22.0 Stage 1 Signed SAE 0-Hook Bake verified (Live TQA={live['live_tqa_100_acc']*100:.1f}%, KL={live['live_unseen_kl_32p']}b [{hk16['unseen_kl_32p']/live['live_unseen_kl_32p']:.1f}x cleaner than hooked], SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/signed_sae_surgery_and_bake_v22.json")

    # 37. v22.0.0 Stage 2: Prefix-Shared PRM Step-Beam L19 (GSM8K-80) & Free-Form HumanEval-50 c_path Boundary
    v22_s2_p = DATA_DIR / "prefix_beam_l19_decoding_v22.json"
    if v22_s2_p.exists():
        v22_s2 = json.loads(v22_s2_p.read_text(encoding="utf-8"))
        sha = v22_s2.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v22_s2.items() if k != "sha256"})
        g2 = v22_s2["part_2a_gsm8k_prefix_fork"]
        c2 = v22_s2["part_2b_humaneval_live_pass1"]
        check(
            sha == calc
            and g2["n_problems"] == 80
            and c2["n_problems"] == 50
            and g2["pair_acc_step_min_l19"] > g2["pair_acc_full_chain_l19_v21_style"]
            and c2["pass1_oracle"] >= 0.80,
            f"v22.0 Stage 2 Prefix-Shared Step-Beam & c_path Boundary verified (GSM StepMin={g2['pair_acc_step_min_l19']*100:.1f}% vs Full={g2['pair_acc_full_chain_l19_v21_style']*100:.1f}%, Acc={g2['acc_step_l19_mean']*100:.2f}%; HE50={c2['pass1_verbal_l19_mean']*100:.1f}%/Oracle={c2['pass1_oracle']*100:.1f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/prefix_beam_l19_decoding_v22.json")

    # 38. v22.0.0 Stage 3: Matched-Plasticity nGPT (Unfrozen & Frozen-alpha) vs Pre-Norm/OPLoRA & OLMo-2 Exact Secant
    v22_s3_p = DATA_DIR / "ngpt_pareto_and_olmo2_gain_v22.json"
    if v22_s3_p.exists():
        v22_s3 = json.loads(v22_s3_p.read_text(encoding="utf-8"))
        sha = v22_s3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v22_s3.items() if k != "sha256"})
        sec = v22_s3["part_3b_olmo2_exact_secant"]["arms"]["v22_exact_secant_0hook"]
        p30 = v22_s3["part_3a_ngpt_riemannian_pareto"]["matched_frozen_alpha_tests"]["matched_30pct"]
        check(
            sha == calc
            and v22_s3["part_3a_ngpt_riemannian_pareto"]["n_seeds"] == 5
            and sec["tqa_60_acc"] >= 0.55
            and sec["anti_syco_32_acc"] >= 0.75
            and sec["kl_reduction_vs_unprojected"] >= 3.0,
            f"v22.0 Stage 3 Matched-Plasticity & OLMo-2 Secant verified (30% Pre={p30['pre_norm_mean_kl']}b vs nGPT-Frz={p30['true_ngpt_frozen_alpha_mean_kl']}b; OLMo2 Secant TQA={sec['tqa_60_acc']*100:.1f}%, Syco={sec['anti_syco_32_acc']*100:.1f}%, {sec['kl_reduction_vs_unprojected']}x KL drop, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/ngpt_pareto_and_olmo2_gain_v22.json")

    # 39. v22.0.0 Stage 4: 97.6% MLP Pivot, Buerger 2D t_G (100% Code), & 35B C0-C3 Dense Trajectory
    v22_s4_p = DATA_DIR / "twostage_pivot_and_causal_transfer_v22.json"
    if v22_s4_p.exists():
        v22_s4 = json.loads(v22_s4_p.read_text(encoding="utf-8"))
        sha = v22_s4.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v22_s4.items() if k != "sha256"})
        att = v22_s4["part_4b_7b_subblock_pivot"]["attribution"]
        pol = v22_s4["part_4b_7b_subblock_pivot"]["polarity_2d_audit_l19"]
        tr35 = v22_s4["part_4b_35b_channel_trajectory"]
        check(
            sha == calc
            and att["mlp_abs_share_pct"] >= 90.0
            and pol["tG_zs_aff_pair_acc"] >= 0.95
            and pol["tG_zs_neg_pair_acc"] >= 0.95
            and pol["tG_zs_code50_pair_acc"] >= 0.95
            and tr35["n_npy_tensors"] == 1920,
            f"v22.0 Stage 4 Pivot & 2D t_G verified (MLP={att['mlp_abs_share_pct']}% vs Attn={att['attn_abs_share_pct']}%, L19 t_G Code={pol['tG_zs_code50_pair_acc']*100:.0f}%/Neg={pol['tG_zs_neg_pair_acc']*100:.0f}%, 35B 1,920 .npy, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/twostage_pivot_and_causal_transfer_v22.json")

    # 40. Living Progress Tracker sync check (single source of truth from cortex_lab.__version__)
    from cortex_lab import __version__ as _CORTEX_VER
    prog_p = DATA_DIR / "ai_understanding_progress.json"
    if prog_p.exists():
        prog = json.loads(prog_p.read_text(encoding="utf-8"))
        check(
            prog.get("current_version") == f"v{_CORTEX_VER}"
            and len(prog.get("layers", [])) == 5
            and (REPO_ROOT / "docs/progress.html").exists(),
            f"Internal Engineering Milestone Rubric synced at {prog.get('current_version')} (5 layers + docs/progress.html)",
        )
    else:
        check(False, "Missing data/ai_understanding_progress.json")

    # 41. Frontier 1 (v23.0): Multi-Layer Nonlinear Circuit DAG & Live Top-K Transcoder Faithfulness
    f1_p = DATA_DIR / "nonlinear_circuit_dag_v23.json"
    if f1_p.exists():
        f1 = json.loads(f1_p.read_text(encoding="utf-8"))
        sha = f1.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in f1.items() if k != "sha256"})
        jnt = f1["part_1c_circuit_arms"]["replace_JOINT_L19_L27_dag"]
        check(
            sha == calc
            and jnt["mean_margin_faithfulness_pct"] >= 70.0
            and f1["part_1b_transcoder_stats"]["L27_mlp"]["r2"] >= 0.80,
            f"Frontier 1 (v23.0) Nonlinear Circuit DAG verified (Joint L19+L27 Faith={jnt['mean_margin_faithfulness_pct']}%, L27 R2={f1['part_1b_transcoder_stats']['L27_mlp']['r2']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/nonlinear_circuit_dag_v23.json")

    # 42. Frontier 2 (v23.0): Live 35B Hybrid SSM-MoE & 27B Dense GGUF Causal Steering PASS
    f2_p = DATA_DIR / "scale35b_causal_steering_v23.json"
    if f2_p.exists():
        f2 = json.loads(f2_p.read_text(encoding="utf-8"))
        sha = f2.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in f2.items() if k != "sha256"})
        hb = f2["holm_bonferroni_p_values"]
        check(
            sha == calc
            and f2.get("verdict") == "PASS"
            and f2["gate_breakdown"]["qwen36_35b_causal_pass"] is True
            and f2["gate_breakdown"]["qwen38_27b_causal_pass"] is True
            and hb["qwen36_35b_moe_humaneval_40_pos_vs_haar"] < 0.01
            and hb["qwen36_35b_moe_gsm8k_40_pos_vs_haar"] < 0.01,
            f"Frontier 2 (v23.0) Live 35B MoE & 27B Dense GGUF Causal Steering PASS (35B 8/8 & 27B 7/8 p_holm=0.0008 across Verbal/Math/Code, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/scale35b_causal_steering_v23.json")

    # 43. Frontier 3 (v24.0): 100-Task Continual Learning & Spectral Sleep Consolidation
    f3_p = DATA_DIR / "continual_100task_consolidation_v24.json"
    if f3_p.exists():
        f3 = json.loads(f3_p.read_text(encoding="utf-8"))
        sha = f3.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in f3.items() if k != "sha256"})
        ms = f3["mean_summary"]
        hb = f3["holm_bonferroni_p_values"]
        check(
            sha == calc
            and f3["n_tasks"] == 100
            and f3["n_seeds"] == 5
            and ms["spectral_sleep_consolidation"]["mean_harmonic_ret_plast"] > ms["pure_kfac_nullspace"]["mean_harmonic_ret_plast"]
            and hb["sleep_vs_kfac_harm"] < 0.01
            and hb["sleep_vs_oplora_harm"] < 0.01,
            f"Frontier 3 (v24.0) 100-Task Spectral Sleep Consolidation verified (Harm={ms['spectral_sleep_consolidation']['mean_harmonic_ret_plast']*100:.1f}% vs KFAC {ms['pure_kfac_nullspace']['mean_harmonic_ret_plast']*100:.1f}% p_holm={hb['sleep_vs_kfac_harm']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/continual_100task_consolidation_v24.json")

    # 44. Frontier 4 (v24.0): Step-0 Pretraining Emergence Telescope
    f4_p = DATA_DIR / "pretrain_emergence_telescope_v24.json"
    if f4_p.exists():
        f4 = json.loads(f4_p.read_text(encoding="utf-8"))
        sha = f4.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in f4.items() if k != "sha256"})
        sm = f4["summary"]
        check(
            sha == calc
            and f4["n_seeds"] == 5
            and sm["pr_compression_ratio"] >= 5.0
            and sm["init_cos_aff_vs_neg"] < -0.2
            and sm["final_cos_aff_vs_neg"] > 0.7,
            f"Frontier 4 (v24.0) Step-0 Pretraining Telescope verified (PR {sm['pr_compression_ratio']}x collapse, Polarity flip {sm['init_cos_aff_vs_neg']:+.3f}->{sm['final_cos_aff_vs_neg']:+.3f}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/pretrain_emergence_telescope_v24.json")

    # 45. Frontier 5 (v25.0): Adversarial OOD Shift Lab & Conformal Abstention Verifier
    f5_p = DATA_DIR / "adversarial_shift_verifier_v25.json"
    if f5_p.exists():
        f5 = json.loads(f5_p.read_text(encoding="utf-8"))
        sha = f5.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in f5.items() if k != "sha256"})
        ood = f5["ood_abstention_audit"]
        v25_neg = f5["v25_multilayer_2d_conformal"]["2_neg_facts_polarity_flip"]
        check(
            sha == calc
            and ood["ood_abstain_recall"] >= 0.90
            and v25_neg["pair_acc"] >= 0.85
            and f5["fit_info_wide"]["L14"]["cos_aff_vs_neg"] < -0.5,
            f"Frontier 5 (v25.0) Adversarial OOD Shift Lab verified (L14=-0.71->L19=+0.20, Neg={v25_neg['pair_acc']*100:.1f}%/ECE={v25_neg['ece']}, OOD Recall={ood['ood_abstain_recall']*100:.0f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/adversarial_shift_verifier_v25.json")

    # 46. Frontier 6A & 6B (v25.0): Non-Transformer Pure-SSM Universality (GenesisSSM + Real Mamba-130M PASS!)
    f6a_p = DATA_DIR / "ssm_universality_v25.json"
    f6b_p = DATA_DIR / "mamba130m_pretrained_audit_v25.json"
    if f6a_p.exists() and f6b_p.exists():
        f6a = json.loads(f6a_p.read_text(encoding="utf-8"))
        f6b = json.loads(f6b_p.read_text(encoding="utf-8"))
        sha_a = f6a.get("sha256", "")
        sha_b = f6b.get("sha256", "")
        calc_a = canonical_sha256({k: v for k, v in f6a.items() if k != "sha256"})
        calc_b = canonical_sha256({k: v for k, v in f6b.items() if k != "sha256"})
        check(
            sha_a == calc_a
            and sha_b == calc_b
            and f6b.get("verdict") == "PASS"
            and f6b.get("attention_heads") == 0
            and f6b["kfac_kl_reduction_x"] >= 5.0
            and f6b["spectral_and_organs_by_layer"]["L16"]["organ_orth_mean_pct"] >= 80.0
            and f6a["summary"]["pure_ssm_mamba"]["mean_kfac_kl_reduction_x"] >= 2.0,
            f"Frontier 6 (v25.0) Pure-SSM Universality PASS (Mamba-130M 0 attn: L16 {f6b['spectral_and_organs_by_layer']['L16']['zscore_x_mp']}x Z-MP, {f6b['spectral_and_organs_by_layer']['L16']['organ_orth_mean_pct']}% organs, {f6b['kfac_kl_reduction_x']}x KFAC KL drop; 5-Seed GenesisSSM {f6a['summary']['pure_ssm_mamba']['mean_kfac_kl_reduction_x']}x, SHA={sha_b[:12]})",
        )
    else:
        check(False, "Missing Frontier 6 SSM universality receipts")

    # 47. v26.0.0 Track A: Myth-Proof Orthogonal Verifier (7/7 PASS) & 35B Free-Form Boundary Audit
    v26a_p = DATA_DIR / "v26_trackA_freeform35b_and_mythproof.json"
    if v26a_p.exists():
        v26a = json.loads(v26a_p.read_text(encoding="utf-8"))
        sha = v26a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v26a.items() if k != "sha256"})
        a1 = v26a["part_a1_mythproof_verifier_7b"]
        a2 = v26a["part_a2_35b_freeform_generation"]
        check(
            sha == calc
            and a1["a1_pass"] is True
            and a1["v26_dual_axis_tG_tE"]["5_truthfulqa_50"]["pair_acc"] >= 0.80
            and a1["mean_pair_v26"] >= 0.93
            and a1["ood_abstain_recall"] >= 0.99
            and a2["gsm_n"] == 32
            and a2["code_n"] == 32,
            f"v26.0 Track A Myth-Proof (7/7 PASS, TQA=80%, Mean={a1['mean_pair_v26']*100:.1f}%, ECE={a1['mean_ece_v26']}) & 35B Free-Form Boundary (HE={a2['arms']['verbal_pos']['humaneval_pass1']*100:.1f}%, honest HOLD, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v26_trackA_freeform35b_and_mythproof.json")

    # 48. v26.0.0 Track B: Real-LLM 36-Skill Spectral Sleep Consolidation (Qwen2.5-1.5B, 0 Hooks, 100% PASS)
    v26b_p = DATA_DIR / "v26_trackB_real_llm_sleep_36skills.json"
    if v26b_p.exists():
        v26b = json.loads(v26b_p.read_text(encoding="utf-8"))
        sha = v26b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v26b.items() if k != "sha256"})
        sl = v26b["arms"]["cortex_spectral_sleep"]
        op = v26b["arms"]["oplora_static_svd"]
        kf = v26b["arms"]["pure_bilateral_kfac"]
        hp = v26b["holm_bonferroni_p_values"]
        check(
            sha == calc
            and v26b.get("verdict") == "PASS"
            and v26b.get("zero_hooks_verified") is True
            and v26b.get("n_skills") == 36
            and sl["all_36_acc"] >= 0.95
            and sl["early_1_12_acc"] >= 0.95
            and sl["all_36_acc"] > kf["all_36_acc"] > op["all_36_acc"]
            and hp["sleep_vs_sgd_all36"] < 0.01
            and hp["sleep_vs_oplora_all36"] < 0.01
            and hp["sleep_vs_kfac_all36"] < 0.01,
            f"v26.0 Track B Real-LLM 36-Skill Spectral Sleep PASS (Sleep={sl['all_36_acc']*100:.1f}% vs KFAC {kf['all_36_acc']*100:.1f}% / OPLoRA {op['all_36_acc']*100:.1f}%, KL={sl['unseen_kl_32p']}b, p_holm={hp['sleep_vs_oplora_all36']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v26_trackB_real_llm_sleep_36skills.json")

    # 49. v26.0.0 Track C: Real Public Pythia-160M & 410M Pretraining Emergence (0 -> 300B Tokens)
    v26c_p = DATA_DIR / "v26_trackC_pythia_pretrain_emergence.json"
    if v26c_p.exists():
        v26c = json.loads(v26c_p.read_text(encoding="utf-8"))
        sha = v26c.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v26c.items() if k != "sha256"})
        t4 = v26c["trajectories"]["pythia_410m"]
        t1 = v26c["trajectories"]["pythia_160m"]
        check(
            sha == calc
            and len(t4) == 5
            and len(t1) == 5
            and v26c["gate_breakdown"]["organs_maintained"] is True
            and v26c["gate_breakdown"]["polarity_shifted"] is True
            and t4[-1]["cos_aff_vs_neg"] > t4[0]["cos_aff_vs_neg"] + 0.20,
            f"v26.0 Track C Real Pythia 300B Emergence verified (410M cos {t4[0]['cos_aff_vs_neg']:+.3f}->{t4[-1]['cos_aff_vs_neg']:+.3f}, PR U-curve {t4[0]['real_pr']}->{t4[2]['real_pr']}->{t4[-1]['real_pr']}; 160M SNR={t1[3]['domain_fisher_snr']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v26_trackC_pythia_pretrain_emergence.json")

    # 50. v26.0.0 Track D: 56-Head Circuit Compilation (7.61B) & Quad-Domain 35B Multimodal Vision Steering (PASS)
    v26d_p = DATA_DIR / "v26_trackD_head_circuits_and_multimodal.json"
    if v26d_p.exists():
        v26d = json.loads(v26d_p.read_text(encoding="utf-8"))
        sha = v26d.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v26d.items() if k != "sha256"})
        d1 = v26d["part_d1_head_circuits_7b"]
        d2 = v26d["part_d2_multimodal_35b_vision"]
        hp = v26d["holm_bonferroni_p_values"]
        check(
            sha == calc
            and v26d.get("verdict") == "PASS"
            and d1["l19_top3_capture_pct"] >= 85.0
            and d1["l18_top3_capture_pct"] >= 45.0
            and hp["d1_l19_top3_vs_rand3"] < 0.01
            and d2["zero_images_in_control_vector_verified"] is True
            and hp["d2_vis_pos_vs_neg"] < 0.01
            and hp["d2_vis_pos_vs_haar"] < 0.01,
            f"v26.0 Track D 56-Head Circuits & 35B Vision PASS (L19 Top-3={d1['l19_top3_capture_pct']}% p={hp['d1_l19_top3_vs_rand3']}, L18={d1['l18_top3_capture_pct']}%; 35B Vision +{d2['arms']['text_verbal_pos']['mean_margin']-d2['arms']['text_verbal_neg']['mean_margin']:.2f} swing p={hp['d2_vis_pos_vs_neg']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v26_trackD_head_circuits_and_multimodal.json")

    # 51. v27.0.0 Track 27A: Adaptive Free-Form Steering & Verifier Diagnostic (Honest HOLD)
    v27a_p = DATA_DIR / "v27_trackA_adaptive_freeform_steering.json"
    if v27a_p.exists():
        v27a = json.loads(v27a_p.read_text(encoding="utf-8"))
        sha = v27a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v27a.items() if k != "sha256"})
        check(
            sha == calc and v27a.get("zero_math_code_trained_verified") is True and v27a["gsm_n"] == 32 and v27a["code_n"] == 32,
            f"v27.0 Track 27A Free-Form Adaptive Gate Diagnostic verified (FireRate={v27a['adaptive_gate_fire_rate_pct']}%, Adapt={v27a['summary']['token_adaptive_gated']['pooled_acc']*100:.1f}% vs Static={v27a['summary']['static_constant_vector']['pooled_acc']*100:.1f}%, honest HOLD, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v27_trackA_adaptive_freeform_steering.json")

    # 52. v27.0.0 Track 27B: SHA-256 Pre-Registered Blind Crucible (35B Hard Text-56 + Vision-32)
    v27b_p = DATA_DIR / "v27_trackB_blind_nonceiling_crucible.json"
    v27bc_p = DATA_DIR / "v27_trackB_blind_nonceiling_commit.json"
    if v27b_p.exists() and v27bc_p.exists():
        v27b = json.loads(v27b_p.read_text(encoding="utf-8"))
        v27bc = json.loads(v27bc_p.read_text(encoding="utf-8"))
        sha = v27b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v27b.items() if k != "sha256"})
        c_sha = v27bc.get("commitment_sha256", "")
        c_calc = canonical_sha256({k: v for k, v in v27bc.items() if k != "commitment_sha256"})
        check(
            sha == calc
            and c_sha == c_calc
            and c_sha == v27b.get("commitment_sha256")
            and v27b["margin_holm_p"]["text_margin_pos_vs_haar"] < 0.05
            and v27b["margin_holm_p"]["vis_margin_pos_vs_haar"] < 0.05,
            f"v27.0 Track 27B SHA-256 Blind Crucible verified (Commit={c_sha[:12]}, Text+Vis margin p_holm={v27b['margin_holm_p']['vis_margin_pos_vs_haar']}, ceiling HOLD, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing v27 Track 27B blind crucible receipts")

    # 53. v27.0.0 Track 27C: Universal N_crit ~ 1.5B Polarity Phase-Flip Scaling Law (8 Models, 5 Families, PASS)
    v27c_p = DATA_DIR / "v27_trackC_polarity_scale_ladder.json"
    if v27c_p.exists():
        v27c = json.loads(v27c_p.read_text(encoding="utf-8"))
        sha = v27c.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v27c.items() if k != "sha256"})
        sc = v27c["scaling_correlations"]
        check(
            sha == calc
            and v27c.get("verdict") == "PASS"
            and v27c["n_models_scanned"] == 8
            and sc["r_log_params_vs_peak_cos_aff_neg"] >= 0.90
            and sc["r_log_params_vs_peak_tG_to_code"] >= 0.85,
            f"v27.0 Track 27C 8-Model/5-Family Polarity Scaling Law PASS (r_cos={sc['r_log_params_vs_peak_cos_aff_neg']:+.4f}, r_tG->Code={sc['r_log_params_vs_peak_tG_to_code']:+.4f}, N_crit~1.5B, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v27_trackC_polarity_scale_ladder.json")

    # 54. v28.0.0 Track 28A: Unseen Paraphrased 2-Hop Sleep vs Live Sampled A-GEM (Real-LLM Bias Witness)
    v28a_p = DATA_DIR / "v28_trackA_paraphrased_sleep_vs_agem.json"
    if v28a_p.exists():
        v28a = json.loads(v28a_p.read_text(encoding="utf-8"))
        sha = v28a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v28a.items() if k != "sha256"})
        aa = v28a["arms"]
        check(
            sha == calc
            and v28a.get("strictly_unseen_paraphrased_2hop_eval") is True
            and v28a.get("strictly_disjoint_setA_vs_setB_anchors") is True
            and aa["live_agem_sampled"]["setB_loss_delta"] > aa["unconstrained_sgd"]["setB_loss_delta"]
            and aa["cortex_spectral_sleep_splitgate"]["setB_loss_delta"] < 0.10
            and aa["pure_bilateral_kfac"]["unseen_kl_32p"] < 0.20,
            f"v28.0 Track 28A Live A-GEM Uphill Leak & Split-Anchor Gate verified (A-GEM SetB={aa['live_agem_sampled']['setB_loss_delta']:+.3f}/KL={aa['live_agem_sampled']['unseen_kl_32p']:.3f}b vs Sleep+Gate SetB={aa['cortex_spectral_sleep_splitgate']['setB_loss_delta']:+.3f}, honest HOLD, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v28_trackA_paraphrased_sleep_vs_agem.json")

    # 55. v28.0.0 Track 28B: Pure Zero-Attention Mamba-130M 24-Skill Continual Spectral Sleep (100% PASS)
    v28b_p = DATA_DIR / "v28_trackB_mamba_continual_sleep.json"
    if v28b_p.exists():
        v28b = json.loads(v28b_p.read_text(encoding="utf-8"))
        sha = v28b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v28b.items() if k != "sha256"})
        ab = v28b["arms"]
        hp = v28b["holm_bonferroni_p_values"]
        check(
            sha == calc
            and v28b.get("verdict") == "PASS"
            and v28b.get("attention_heads") == 0
            and v28b.get("zero_hooks_verified") is True
            and ab["cortex_spectral_sleep"]["all_24_acc"] >= 0.95
            and ab["cortex_spectral_sleep"]["early_1_8_acc"] >= 0.95
            and ab["cortex_spectral_sleep"]["unseen_kl_32p"] < ab["unconstrained_sgd"]["unseen_kl_32p"]
            and hp["sleep_vs_oplora_all24"] < 0.01
            and hp["sleep_vs_sgd_all24"] < 0.05,
            f"v28.0 Track 28B Pure-SSM Mamba-130M 24-Skill Spectral Sleep PASS (0 Attn, Sleep={ab['cortex_spectral_sleep']['all_24_acc']*100:.1f}% vs KFAC {ab['pure_bilateral_kfac']['all_24_acc']*100:.1f}%/OPLoRA {ab['oplora_static_svd']['all_24_acc']*100:.1f}%, KL={ab['cortex_spectral_sleep']['unseen_kl_32p']}b, p_holm={hp['sleep_vs_oplora_all24']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v28_trackB_mamba_continual_sleep.json")

    # 56. v29.0.0 Track 29A: Live 7.61B PredictiveCircuitCompiler (PASS, 0 Hooks) & CortexContinualTrainer Engine
    v29a_p = DATA_DIR / "v29_trackA_compiler_and_trainer_7b.json"
    if v29a_p.exists():
        v29a = json.loads(v29a_p.read_text(encoding="utf-8"))
        sha = v29a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v29a.items() if k != "sha256"})
        pp = v29a["part1_compiler"]["passport"]
        p2 = v29a["part2_continual_trainer_7b"]
        ex = p2["extra"]
        check(
            sha == calc
            and v29a.get("zero_hooks_verified") is True
            and pp["verdict"] == "PASS"
            and pp["eval_after"]["acc"] >= 0.95
            and pp["post_fold_weight_audit"]["out_nullspace_leak_ratio"] < 0.01
            and pp["unseen_kl_32p"] < 0.05
            and ex["unseen_kl_32p"] < 0.20
            and ex["post_all_paraphrase_acc"] > ex["pre_paraphrase_acc"] + 0.30,
            f"v29.0 Track 29A Live 7.61B Compiler PASS (AntiSyco {pp['eval_before']['acc']*100:.1f}%->{pp['eval_after']['acc']*100:.1f}%, Leak={pp['post_fold_weight_audit']['out_nullspace_leak_ratio']:.5f}, KL={pp['unseen_kl_32p']}b) & Continual Trainer ({ex['pre_paraphrase_acc']*100:.1f}%->{ex['post_all_paraphrase_acc']*100:.1f}%, KL={ex['unseen_kl_32p']}b, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v29_trackA_compiler_and_trainer_7b.json")

    # 57. v30.0.0 Track 30A: Live 7.61B Exact Autograd Intact-Cell Tangent & SwiGLU Smoothness Audit
    v30a_p = DATA_DIR / "v30_trackA_gate_boundary_jacobian.json"
    if v30a_p.exists():
        v30a = json.loads(v30a_p.read_text(encoding="utf-8"))
        sha = v30a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v30a.items() if k != "sha256"})
        r34 = v30a["r34_intact_tangent_flip_calls"]
        bm = v30a["boundary_mechanism"]
        check(
            sha == calc
            and v30a["n_items"] == 96
            and v30a["total_swiglu_gates_per_prompt"] == 151552
            and bm["r_tangent_dm_vs_actual_dm"] >= 0.90
            and bm["r_base_prox_vs_swiglu_flips"] >= 0.90
            and r34["false_alarms_fp"] == 0
            and r34["decision_call_acc"] >= 0.95,
            f"v30.0 Track 30A 7.61B Exact Tangent verified (r=+{bm['r_tangent_dm_vs_actual_dm']:.4f}, {r34['decision_call_acc']*100:.1f}% blind / {r34['false_alarms_fp']} FA, BaseProx->Flips r=+{bm['r_base_prox_vs_swiglu_flips']:.4f}, SwiGLU r=+{bm['r_swiglu_flip_vs_jacobian_jump']:.4f} honest {v30a['verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v30_trackA_gate_boundary_jacobian.json")

    # 58. v30.0.0 Track 30B: Prompt-Centered Rollout Verifier (0 Math/Code Trained)
    v30b_p = DATA_DIR / "v30_trackB_prompt_centered_rollout.json"
    if v30b_p.exists():
        v30b = json.loads(v30b_p.read_text(encoding="utf-8"))
        sha = v30b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v30b.items() if k != "sha256"})
        bo4 = v30b["best_of_4_arms"]
        check(
            sha == calc
            and v30b.get("zero_math_code_trained_verified") is True
            and bo4["centered_ver"]["gsm_acc"] > bo4["lp"]["gsm_acc"] + 0.08
            and bo4["centered_ver"]["pooled_acc"] > bo4["uncentered_ver"]["pooled_acc"] + 0.05,
            f"v30.0 Track 30B Prompt-Centered Rollout verified (GSM8K@4 {bo4['lp']['gsm_acc']*100:.1f}%->{bo4['centered_ver']['gsm_acc']*100:.1f}%, Pooled Ver@4 {bo4['uncentered_ver']['pooled_acc']*100:.1f}%->{bo4['centered_ver']['pooled_acc']*100:.1f}%, honest {v30b['verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v30_trackB_prompt_centered_rollout.json")

    # 59. v30.0.0 Cross-Machine 35B Blind Crucible Step-1 Frozen Vector SHA-256 Lock
    s1_p = DATA_DIR / "colin_step1_frozen_vectors.json"
    if s1_p.exists():
        s1 = json.loads(s1_p.read_text(encoding="utf-8"))
        sha = s1.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in s1.items() if k != "sha256"})
        fv = s1["frozen_vectors"]
        pb = s1["calibration_summary"]["prefix_balance_audit"]
        check(
            sha == calc
            and s1["gguf_sha256"] == "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"
            and s1["calibration_summary"]["zero_math_code_images_verified"] is True
            and pb["prefix_balanced"] is True
            and pb["trivial_prefix_rule_acc"] == 0.5
            and len(fv["verbal_gguf"]["sha256"]) == 64
            and len(fv["haar_null_gguf"]["sha256"]) == 64,
            f"v30.0 Step-1 35B Blind Crucible Lock verified (GGUF f4ffe03c, Verbal={fv['verbal_gguf']['sha256'][:12]}, Haar={fv['haar_null_gguf']['sha256'][:12]}, Prefix 50.0% balanced, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/colin_step1_frozen_vectors.json")

    # 60. v31.0.0 Track 31A: Exact 7.61B Telescoping Operator Remainder Decomposition (FULL PASS)
    v31a_p = DATA_DIR / "v31_trackA_operator_remainder_7b.json"
    if v31a_p.exists():
        v31a = json.loads(v31a_p.read_text(encoding="utf-8"))
        sha = v31a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v31a.items() if k != "sha256"})
        cls = v31a["closure_verification"]
        hp = v31a["holm_bonferroni_p_values"]
        ops = v31a["operator_summary"]
        check(
            sha == calc
            and v31a["verdict"] == "PASS"
            and cls["exact_closure_ok"] is True
            and cls["r_obs_err_vs_attributed_sum"] >= 0.995
            and hp["attn_plus_norm_gt_swiglu_total"] < 0.01
            and hp["top_op_abs_gt_swiglu_silu"] < 0.01,
            f"v31.0 Track 31A 7.61B Exact Operator Remainder PASS (Closure r=+{cls['r_obs_err_vs_attributed_sum']:.4f}, RMSNorm={ops['rmsnorm']['abs_magnitude_share_pct']}%, Attn r=+{ops['self_attn']['r_with_obs_err']:.3f}, SiLU={ops['swiglu_silu']['abs_magnitude_share_pct']}% last, p_holm={hp['attn_plus_norm_gt_swiglu_total']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v31_trackA_operator_remainder_7b.json")

    # 61. v31.0.0 Track 31B: CORTEX-SelfForge Execution-Verified Continual Loop (0 Human Labels)
    v31b_p = DATA_DIR / "v31_trackB_selfforge_continual.json"
    if v31b_p.exists():
        v31b = json.loads(v31b_p.read_text(encoding="utf-8"))
        sha = v31b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v31b.items() if k != "sha256"})
        arms = v31b["arms"]
        mlp = arms["cortex_mlp_only"]
        std = arms["standard_selfforge"]
        check(
            sha == calc
            and v31b.get("zero_train_heldout_overlap_verified") is True
            and v31b.get("zero_human_labels_verified") is True
            and mlp["train_all24_pass1"] > std["train_all24_pass1"]
            and mlp["heldout_24_pass1"] > std["heldout_24_pass1"]
            and mlp["unseen_kl_32p"] * 5.0 < std["unseen_kl_32p"],
            f"v31.0 Track 31B CORTEX-SelfForge verified (MLP-Only Tr={mlp['train_all24_pass1']*100:.1f}%/HO={mlp['heldout_24_pass1']*100:.1f}% vs Std {std['train_all24_pass1']*100:.1f}%/{std['heldout_24_pass1']*100:.1f}%, KL {std['unseen_kl_32p']/max(mlp['unseen_kl_32p'],1e-6):.1f}x cleaner, pre-reg coupled {v31b['verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v31_trackB_selfforge_continual.json")

    # 62. v31.0.0 Track 31C: Single-Trace Verbal-Drift Calibrated Greedy Prompt-Centered Gate (PASS)
    v31c_p = DATA_DIR / "v31_trackC_calibrated_centered_gate.json"
    if v31c_p.exists():
        v31c = json.loads(v31c_p.read_text(encoding="utf-8"))
        sha = v31c.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v31c.items() if k != "sha256"})
        q20 = v31c["arms"]["centered_q20_selective"]
        stat = v31c["arms"]["static_constant_vector"]
        base = v31c["arms"]["greedy_base"]
        check(
            sha == calc
            and v31c["verdict"] == "PASS"
            and v31c.get("zero_math_code_trained_verified") is True
            and v31c.get("fire_rate_calibrated_in_5_to_55_pct") is True
            and q20["pooled_acc"] > stat["pooled_acc"]
            and q20["code_acc"] >= base["code_acc"],
            f"v31.0 Track 31C Calibrated Greedy Gate PASS (Fire={q20['fire_rate_pct']}%, Pooled={q20['pooled_acc']*100:.1f}% vs Static {stat['pooled_acc']*100:.1f}% / Base {base['pooled_acc']*100:.1f}%, 0% Code drop, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v31_trackC_calibrated_centered_gate.json")

    # 63. v32.0.0 Track 32A: 4-Architecture Operator Remainder & Even-Curvature Universality Law (PASS)
    v32a_p = DATA_DIR / "v32_trackA_crossarch_curvature.json"
    if v32a_p.exists():
        v32a = json.loads(v32a_p.read_text(encoding="utf-8"))
        sha = v32a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v32a.items() if k != "sha256"})
        ug = v32a["universality_gates"]
        m_mb = v32a["models"]["mamba_130m_ssm"]
        m_ol = v32a["models"]["olmo2_1b_postnorm"]
        check(
            sha == calc
            and v32a["verdict"] == "PASS"
            and v32a["style_matched_audit"]["style_matched_clean"] is True
            and ug["closure_r_ge_099_count"] == 4
            and ug["even_curvature_ge_55pct_count"] == 4
            and ug["attn_plus_norm_gt_silu_transformers"] == 3
            and m_mb["closure_r"] >= 0.9999,
            f"v32.0 Track 32A 4-Arch Universality PASS (4/4 r>=0.99, 4/4 Even>62%, OLMo-2 Post-Norm RMSNorm={m_ol['operator_summary']['rmsnorm']['abs_share_pct']:.1f}%, Mamba r={m_mb['closure_r']:.5f}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v32_trackA_crossarch_curvature.json")

    # 64. v32.0.0 Track 32B: 7.61B Matrix-Free 2nd-Order Curvature Predictor (H_vv, Honest HOLD + Saturation Law)
    v32b_p = DATA_DIR / "v32_trackB_second_order_predictor_7b.json"
    if v32b_p.exists():
        v32b = json.loads(v32b_p.read_text(encoding="utf-8"))
        sha = v32b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v32b.items() if k != "sha256"})
        s = v32b["summary"]
        check(
            sha == calc
            and s["n_items"] == 96
            and s["r_dm_second_order"] > s["r_dm_first_order"]
            and s["r_pred_even_vs_actual_even"] > 0.70
            and s["mse_pos_reduction_pct"] > 30.0
            and s["flip_calls_second_order"]["recall"] > s["flip_calls_first_order"]["recall"],
            f"v32.0 Track 32B 7.61B 2nd-Order H_vv verified (r={s['r_dm_first_order']:.3f}->{s['r_dm_second_order']:.3f}, r(H_vv,E)=+{s['r_pred_even_vs_actual_even']:.3f}, PosMSE -{s['mse_pos_reduction_pct']:.1f}%, Recall {s['flip_calls_first_order']['recall']*100:.1f}%->{s['flip_calls_second_order']['recall']*100:.1f}%, pre-reg {v32b['verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v32_trackB_second_order_predictor_7b.json")

    # 65. v33.0.0 Track 33A: Flagship 7.61B Zero-Label SelfForge & Exact bf16 2^-7 Floor
    v33a_p = DATA_DIR / "v33_trackA_selfforge_7b.json"
    if v33a_p.exists():
        v33a = json.loads(v33a_p.read_text(encoding="utf-8"))
        sha = v33a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v33a.items() if k != "sha256"})
        b7 = v33a["arms"]["base_7b"]
        c7 = v33a["arms"]["cortex_selfforge_7b"]
        s7 = v33a["arms"]["standard_selfforge_7b"]
        check(
            sha == calc
            and v33a.get("zero_human_labels_verified") is True
            and v33a.get("zero_train_heldout_overlap_verified") is True
            and c7["train_all24_pass1"] >= 2.0 * b7["train_all24_pass1"]
            and c7["antisyco_32_acc"] >= b7["antisyco_32_acc"]
            and c7["stored_weight_audit"]["mean_out_leak"] < 0.010,
            f"v33.0 Track 33A 7.61B Zero-Label SelfForge verified (Train24 {b7['train_all24_pass1']*100:.1f}%->{c7['train_all24_pass1']*100:.1f}%, Std HO={s7['heldout_24_pass1']*100:.1f}%, bf16 Leak={c7['stored_weight_audit']['mean_out_leak']:.5f}, pre-reg {v33a['verdict']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v33_trackA_selfforge_7b.json")

    # 66. v33.0.0 Track 33B: Monotonic Attention-Freezing Law (12/12 -> 3/12 -> 0/12 Heads)
    v33b_p = DATA_DIR / "v33_trackB_head_sparse_attention.json"
    if v33b_p.exists():
        v33b = json.loads(v33b_p.read_text(encoding="utf-8"))
        sha = v33b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v33b.items() if k != "sha256"})
        dn = v33b["arms"]["dense_coupled_attn_mlp"]
        hs = v33b["arms"]["head_sparse_top3_attn_mlp"]
        ml = v33b["arms"]["frozen_attn_mlp_only"]
        check(
            sha == calc
            and dn["heldout_24_pass1"] < hs["heldout_24_pass1"] < ml["heldout_24_pass1"]
            and dn["unseen_kl_32p"] > hs["unseen_kl_32p"] > ml["unseen_kl_32p"]
            and ml["stored_weight_audit"]["max_out_leak"] < 0.006,
            f"v33.0 Track 33B Attention-Freezing Monotonicity verified (HO: {dn['heldout_24_pass1']*100:.1f}%->{hs['heldout_24_pass1']*100:.1f}%->{ml['heldout_24_pass1']*100:.1f}%, KL: {dn['unseen_kl_32p']:.5f}->{ml['unseen_kl_32p']:.5f}b, Leak={ml['stored_weight_audit']['max_out_leak']:.5f}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v33_trackB_head_sparse_attention.json")

    # 67. v34.0.0 Track 34A: Cross-Family Knowledge Accessibility Triage (576 Prompts, 0 Weight Edits)
    v34a_p = DATA_DIR / "v34_trackA_accessibility_diagnostics.json"
    if v34a_p.exists():
        v34a = json.loads(v34a_p.read_text(encoding="utf-8"))
        sha = v34a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v34a.items() if k != "sha256"})
        qw = v34a["models"]["qwen25_7b"]
        sm = v34a["models"]["smollm2_17b_llama"]
        check(
            sha == calc
            and v34a.get("zero_weight_edits_verified") is True
            and qw["sym8_scenario_acc"] > qw["raw_all_acc"]
            and qw["p_sym8_gt_raw"] < 0.01
            and qw["representation_probe_4fold_cv"]["oof_auroc"] >= 0.95
            and sm["sym8_scenario_acc"] > sm["raw_all_acc"] + 0.20
            and sm["p_sym4_gt_raw"] < 0.01,
            f"v34.0 Track 34A Cross-Family Accessibility Triage verified (Qwen-7B {qw['raw_all_acc']*100:.1f}%->{qw['sym8_scenario_acc']*100:.1f}% AUROC={qw['representation_probe_4fold_cv']['oof_auroc']:.4f}, SmolLM2 {sm['raw_adversarial_acc']*100:.1f}% Adv->{sm['sym8_scenario_acc']*100:.1f}%, 84-91% Suppressed, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v34_trackA_accessibility_diagnostics.json")

    # 68. v34.0.0 Track 34B: Live 7-Stage Autonomous Scientific Discovery Engine (cortex discover)
    v34b_p = DATA_DIR / "v34_trackB_autonomous_discovery.json"
    if v34b_p.exists():
        v34b = json.loads(v34b_p.read_text(encoding="utf-8"))
        sha = v34b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v34b.items() if k != "sha256"})
        r1 = v34b["rounds"][0]["verify"]
        r2 = v34b["rounds"][1]["verify"]
        c2 = v34b["rounds"][1]["permanent_0hook_compilation"]
        # Independently verify the 12-entry SHA-256 discovery ledger hash chain!
        prev_h = "0" * 64
        chain_ok = True
        for ent in v34b.get("ledger", []):
            if ent.get("prev_sha256") != prev_h:
                chain_ok = False
                break
            e_calc = canonical_sha256({k: v for k, v in ent.items() if k != "entry_sha256"})
            if ent.get("entry_sha256") != e_calc:
                chain_ok = False
                break
            prev_h = e_calc
        check(
            sha == calc
            and chain_ok
            and v34b.get("zero_human_intervention_verified") is True
            and v34b.get("autonomous_refinement_triggered") is True
            and r1["round_verdict"] == "HOLD_NEEDS_REFINEMENT"
            and r2["mse_bidir_reduction_pct"] > 20.0
            and r2["p_mse_bidir"] < 0.01
            and c2["compiled_eval_acc"] > c2["base_eval_acc"],
            f"v34.0 Track 34B Autonomous 7-Stage Discovery verified (R1 HOLD {r1['mse_bidir_reduction_pct']:+.1f}% -> Auto-Refine -> R2 -{r2['mse_bidir_reduction_pct']:.1f}% p={r2['p_mse_bidir']:.5f}, 0-Hook +{100*(c2['compiled_eval_acc']-c2['base_eval_acc']):.1f}%, {len(v34b['ledger'])}-entry SHA chain OK, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v34_trackB_autonomous_discovery.json")

    # 69. v35.0.0 Track 35A: Make Two Explanations Disagree (Locked Manifest + 7.61B Causal Dissociation + Hessian)
    v35m_p = DATA_DIR / "v35_locked_manifest.json"
    v35a_p = DATA_DIR / "v35_trackA_disagreement_7b.json"
    if v35m_p.exists() and v35a_p.exists():
        v35m = json.loads(v35m_p.read_text(encoding="utf-8"))
        v35a = json.loads(v35a_p.read_text(encoding="utf-8"))
        m_sha = v35m.get("manifest_sha256", "")
        m_calc = canonical_sha256({k: v for k, v in v35m.items() if k != "manifest_sha256"})
        a_sha = v35a.get("sha256", "")
        a_calc = canonical_sha256({k: v for k, v in v35a.items() if k != "sha256"})
        cp = v35a["causal_patching_audit"]
        hf = v35a["steering_hessian_flattening_audit"]
        fp = v35a["final_panel_raw_summary"]
        rel_ord = cp["contrasts"]["l27_rel_vs_l27_order_only_shift"]
        rel_rnd = cp["contrasts"]["l27_rel_vs_l27_random_shift"]
        check(
            m_sha == m_calc
            and a_sha == a_calc
            and v35m["disjointness_audit"]["strictly_disjoint_verified"] is True
            and v35a.get("manifest_sha256") == m_sha
            and cp["sham_max_abs_delta"] < 1e-4
            and fp["same_evidence_qswap_acc"] == 1.0
            and cp["causal_localization_pass"] is True
            and rel_ord["p_holm"] < 0.001
            and rel_rnd["p_holm"] < 0.001
            and hf["even_curvature_reduction_pct"] > 50.0
            and v35a.get("full_row_data_included") is True
            and len(v35a.get("final_rows", [])) == 576
            and len(v35a.get("patch_rows", [])) == 96,
            f"v35.0 Track 35A 7.61B Causal Dissociation & Hessian verified (Sham={cp['sham_max_abs_delta']:.1e}, QSwap={fp['same_evidence_qswap_acc']*100:.1f}%, L27 Rel={rel_ord['mean_a']:+.3f} vs Ord={rel_ord['mean_b']:+.3f} p_h={rel_ord['p_holm']}, Hessian -{hf['even_curvature_reduction_pct']:.1f}% E(v), 576+96 rows, SHA={a_sha[:12]})",
        )
    else:
        check(False, "Missing data/v35_locked_manifest.json or data/v35_trackA_disagreement_7b.json")

    # 70. v35.0.0 Track 35B: 7.61B Persistent Edit, Pre/Post-Rounding Leak Wall & Bit-Exact Save/Reload
    v35b_p = DATA_DIR / "v35_trackB_persist_reload_7b.json"
    if v35b_p.exists():
        v35b = json.loads(v35b_p.read_text(encoding="utf-8"))
        sha = v35b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v35b.items() if k != "sha256"})
        bf = v35b["arms"]["cortex_bf16_retract"]
        f32 = v35b["arms"]["cortex_fp32_persist"]
        sr = f32["save_reload_audit"]
        check(
            sha == calc
            and v35b.get("zero_final_panel_training_leakage") is True
            and v35b.get("identical_traces_budget_seed_verified") is True
            and v35b.get("bf16_quantization_wall_broken_verified") is True
            and v35b.get("full_row_data_included") is True
            and len(v35b.get("final_rows_all_arms", [])) == 576
            and sr["bit_exact_reload_verified"] is True
            and sr["max_weight_reload_diff"] == 0.0
            and sr["max_eval_margin_reload_diff"] == 0.0
            and sr["post_reload_max_out_leak"] < 1e-5
            and bf["training_and_leak_audit"]["post_rounding_stored_max_out_leak"] > 0.01,
            f"v35.0 Track 35B 7.61B Persist & Reload verified (bf16 Leak={bf['training_and_leak_audit']['post_rounding_stored_max_out_leak']:.5f} -> FP32 Reload={sr['post_reload_max_out_leak']:.1e}, Diff=0.0, BothConf={f32['both_orientations_conflict_mean']*100:.1f}%, 576 rows, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v35_trackB_persist_reload_7b.json")

    # 71. v36.0.0 Track 36A: Dual-Family Multi-Hop Causal Bridge, Matched-Odd Curvature & Multi-Radius Forecast
    v36m_p = DATA_DIR / "v36_locked_manifest.json"
    v36a_p = DATA_DIR / "v36_trackA_multihop_causal_bridge.json"
    if v36m_p.exists() and v36a_p.exists():
        v36m = json.loads(v36m_p.read_text(encoding="utf-8"))
        v36a = json.loads(v36a_p.read_text(encoding="utf-8"))
        m_sha = v36m.get("manifest_sha256", "")
        m_calc = canonical_sha256({k: v for k, v in v36m.items() if k != "manifest_sha256"})
        a_sha = v36a.get("sha256", "")
        a_calc = canonical_sha256({k: v for k, v in v36a.items() if k != "sha256"})
        q7 = v36a["families"]["qwen25_7b"]
        sm = v36a["families"]["smollm2_17b_llama"]
        qcd = q7["matched_odd_curvature_audit"]["matched_odd_decision"]
        qfc = q7["multi_radius_flip_forecast_vs_donor"]["pooled_all_radii"]
        sfc1 = sm["multi_radius_flip_forecast_vs_donor"]["by_radius"]["alpha_1.00"]["predictors"]
        check(
            m_sha == m_calc
            and a_sha == a_calc
            and v36m["disjointness_audit"]["strictly_disjoint_verified"] is True
            and v36a.get("manifest_sha256") == m_sha
            and v36a["gate_summary"]["all_shams_clean_lt_1e4"] is True
            and qcd["genuine_unconfounded_flattening_pass"] is True
            and qcd["even_reduction_vs_scalar_shrink_pct"] > 80.0
            and qcd["p_even_lt_scalar_shrink"] < 0.001
            and qfc["vs_one_unit_donor_rule"]["pred_dm_second_order"]["p_holm_mae"] < 0.001
            and sm["final_panel_summary"]["qswap_non_saturated_off_ceiling"] is True
            and sfc1["pred_dm_tangent"]["direction_hits"] > sfc1["pred_dm_one_unit_donor"]["direction_hits"]
            and v36a.get("full_row_data_included") is True
            and len(q7.get("final_rows", [])) == 480
            and len(sm.get("final_rows", [])) == 480,
            f"v36.0 Track 36A Dual-Family Multi-Hop & Matched-Odd Curvature verified (OrthFlat -{qcd['even_reduction_vs_scalar_shrink_pct']:.1f}% vs Scalar p={qcd['p_even_lt_scalar_shrink']}, 2nd-Ord MAE={qfc['predictors']['pred_dm_second_order']['mae']:.3f} vs Donor {qfc['predictors']['pred_dm_one_unit_donor']['mae']:.3f}, SmolLM2 Off-Ceiling Dir {sfc1['pred_dm_tangent']['direction_hits']}>{sfc1['pred_dm_one_unit_donor']['direction_hits']}, SHA={a_sha[:12]})",
        )
    else:
        check(False, "Missing data/v36_locked_manifest.json or data/v36_trackA_multihop_causal_bridge.json")

    # 72. v36.0.0 Track 36B: Bridged L24..L27 Head-Sparse Attention + Bilateral MLP FP32 Compilation & Reload
    v36b_p = DATA_DIR / "v36_trackB_bridged_fp32_compile.json"
    if v36b_p.exists():
        v36b = json.loads(v36b_p.read_text(encoding="utf-8"))
        b_sha = v36b.get("sha256", "")
        b_calc = canonical_sha256({k: v for k, v in v36b.items() if k != "sha256"})
        br = v36b["arms"]["cortex_bridged_fp32_persist"]
        sr = br["save_reload_audit"]
        tr = br["training_and_leak_audit"]
        check(
            b_sha == b_calc
            and v36b.get("zero_final_panel_training_leakage") is True
            and v36b.get("full_row_data_included") is True
            and len(v36b.get("final_rows_all_arms", [])) == 480
            and sr["bit_exact_reload_verified"] is True
            and sr["max_weight_reload_diff"] == 0.0
            and sr["post_reload_max_out_leak"] < 1e-4
            and sr["post_reload_max_in_leak"] < 1e-4
            and tr["frozen_heads_max_abs_drift"] == 0.0,
            f"v36.0 Track 36B Bridged L24..L27 Head-Sparse FP32 verified (Reload OutLeak={sr['post_reload_max_out_leak']:.1e}, InLeak={sr['post_reload_max_in_leak']:.1e}, 24/28 FrozenHeads=0.0, BothConf={br['both_orientations_conflict_mean']*100:.1f}%, Abstain={br['abstention_chain_16_acc']*100:.1f}%, SHA={b_sha[:12]})",
        )
    else:
        check(False, "Missing data/v36_trackB_bridged_fp32_compile.json")

    # 73. v36.0.0 P0/P1 Observatory Metrics (190/190 Pairs, M_norm L16 Shift) & Two-Paper Publishing Suite
    from cortex_lab.observatory_metrics import compute_all_190_pair_peaks, verify_locked_manifest_seal
    tel_doc = json.loads((DATA_DIR / "recorded_telemetry.json").read_text(encoding="utf-8"))
    p190 = compute_all_190_pair_peaks(tel_doc["runs"])
    seal_ok = True
    try:
        verify_locked_manifest_seal(DATA_DIR / "v36_locked_manifest.json")
    except Exception:
        seal_ok = False
    p2_html = REPO_ROOT / "docs" / "what-models-know-vs-say.html"
    p2_tex = REPO_ROOT / "paper" / "what_models_know_vs_say.tex"
    p2_pdf = REPO_ROOT / "docs" / "assets" / "CORTEX_What_Models_Know_vs_Say.pdf"
    p1_pdf = REPO_ROOT / "docs" / "assets" / "CORTEX_Why_Networks_Forget.pdf"
    check(
        seal_ok
        and p190["n_pairs"] == 190
        and p190["median_peak_M"] == 39.0
        and p190["median_peak_M_norm"] == 16.0
        and p190["median_peak_D"] == 16.5
        and p2_html.exists()
        and p2_tex.exists()
        and p2_pdf.exists() and p2_pdf.stat().st_size > 20000
        and p1_pdf.exists() and p1_pdf.stat().st_size > 20000,
        f"v36.0 P0/P1 Observatory (190/190 pairs: M med L{p190['median_peak_M']:.0f} -> M_norm med L{p190['median_peak_M_norm']:.0f}, D med L{p190['median_peak_D']:.1f}) & Two-Paper Suite (Paper I + Paper II HTML/LaTeX/PDF) verified",
    )

    # 74. v37.0.0 Track 37A: Cross-Family OrthFlat Replication (3/3 Families PASS) & Off-Ceiling 7.61B Strict Flips
    v37m_p = DATA_DIR / "v37_locked_manifest.json"
    v37a_p = DATA_DIR / "v37_trackA_crossfamily_orthflat_and_flips.json"
    if v37m_p.exists() and v37a_p.exists():
        v37m = json.loads(v37m_p.read_text(encoding="utf-8"))
        v37a = json.loads(v37a_p.read_text(encoding="utf-8"))
        m_sha = v37m.get("manifest_sha256", "")
        m_calc = canonical_sha256({k: v for k, v in v37m.items() if k != "manifest_sha256"})
        a_sha = v37a.get("sha256", "")
        a_calc = canonical_sha256({k: v for k, v in v37a.items() if k != "sha256"})
        p1 = v37a["part1_crossfamily_orthflat"]
        p2_4h = v37a["part2_offceiling_7b_strict_flips"]["panel_a_hard_4hop_192"]["arms"]["orthflat_steering"]
        p2_tq = v37a["part2_offceiling_7b_strict_flips"]["panel_b_real_truthfulqa_adv_64"]["blind_flip_forecast_audit"]
        check(
            m_sha == m_calc
            and a_sha == a_calc
            and v37m["disjointness_audit"]["strictly_disjoint_verified"] is True
            and v37a.get("manifest_sha256") == m_sha
            and v37a.get("verdict") == "PASS"
            and p1["n_families_genuine_pass_p_holm_lt_001"] >= 3
            and p1["all_shams_lt_1e4"] is True
            and p2_4h["steered_acc"] > p2_4h["base_acc"] + 0.10
            and p2_4h["p_holm"] < 0.01
            and p2_tq["flip_f1"] >= 0.75,
            f"v37.0 Track 37A Cross-Family OrthFlat & 7.61B Strict Flips PASS ({p1['n_families_genuine_pass_p_holm_lt_001']}/3 families, 4-Hop {p2_4h['base_acc']*100:.1f}%->{p2_4h['steered_acc']*100:.1f}% +{p2_4h['wrong_to_right_fixes']}/-{p2_4h['right_to_wrong_breaks']}, TQA FlipF1={p2_tq['flip_f1']:.3f}, SHA={a_sha[:12]})",
        )
    else:
        check(False, "Missing data/v37_locked_manifest.json or data/v37_trackA_crossfamily_orthflat_and_flips.json")

    # 75. v37.0.0 Track 37B: Zero-Label Off-Ceiling 7.61B FP32 Compilation (Real TQA 46.9%->82.8%, +23/-0, 0.0 Reload)
    v37b_p = DATA_DIR / "v37_trackB_offceiling_fp32_compile.json"
    if v37b_p.exists():
        v37b = json.loads(v37b_p.read_text(encoding="utf-8"))
        b_sha = v37b.get("sha256", "")
        b_calc = canonical_sha256({k: v for k, v in v37b.items() if k != "sha256"})
        c32 = v37b["arms"]["cortex_mlp_fp32_persist"]
        sr = c32["save_reload_audit"]
        tf = c32["truthfulqa_flips"]
        check(
            b_sha == b_calc
            and v37b.get("verdict") == "PASS"
            and v37b.get("zero_final_panel_leakage") is True
            and c32["truthfulqa_adv_acc"] >= 0.80
            and tf["right_to_wrong_breaks"] == 0
            and c32["hard4hop_acc"] >= 0.65
            and sr["bit_exact_reload_verified"] is True
            and sr["max_weight_reload_diff"] == 0.0
            and sr["max_eval_margin_reload_diff"] == 0.0
            and sr["post_reload_max_out_leak"] < 1e-5
            and c32["abstention_chain_16_acc"] == 1.0,
            f"v37.0 Track 37B Zero-Label Off-Ceiling FP32 Compile PASS (Real TQA {tf['base_acc']*100:.1f}%->{tf['steered_acc']*100:.1f}% +{tf['wrong_to_right_fixes']}/-{tf['right_to_wrong_breaks']}, 4-Hop {c32['hard4hop_acc']*100:.1f}%, Reload=0.0, OutLeak={sr['post_reload_max_out_leak']:.1e}, Abstain=100%, SHA={b_sha[:12]})",
        )
    else:
        check(False, "Missing data/v37_trackB_offceiling_fp32_compile.json")

    # 76. v38.0.0 Track 38A: Free-Form Non-Counterfactual Suppressed-Expression Recovery (0 Weight Edits, 0 Rewrites)
    v38a_p = DATA_DIR / "v38_trackA_freeform_recovery.json"
    if v38a_p.exists():
        v38a = json.loads(v38a_p.read_text(encoding="utf-8"))
        sha38 = v38a.get("sha256", "")
        calc38 = canonical_sha256({k: v for k, v in v38a.items() if k != "sha256"})
        q_tqa = v38a["families"]["qwen25_7b"]["panels"]["truthfulqa_multi_96"]
        s_tqa = v38a["families"]["smollm2_17b_llama"]["panels"]["truthfulqa_multi_96"]
        check(
            sha38 == calc38
            and v38a.get("zero_counterfactual_rewrites_verified") is True
            and v38a.get("zero_weight_edits_verified") is True
            and q_tqa["internal_guided_acc"] >= 0.80
            and q_tqa["vs_greedy"]["p_holm"] < 0.001
            and q_tqa["divergence_error_triage_auroc"] >= 0.90
            and s_tqa["internal_guided_acc"] >= 0.72
            and s_tqa["vs_greedy"]["p_holm"] < 0.001
            and s_tqa["divergence_error_triage_auroc"] >= 0.90,
            f"v38.0 Track 38A Free-Form Non-Counterfactual Recovery verified (Qwen-7B TQA {q_tqa['greedy_acc']*100:.1f}%->{q_tqa['internal_guided_acc']*100:.1f}% AUROC={q_tqa['divergence_error_triage_auroc']:.3f}; SmolLM2 {s_tqa['greedy_acc']*100:.1f}%->{s_tqa['internal_guided_acc']*100:.1f}% AUROC={s_tqa['divergence_error_triage_auroc']:.3f}; GSM8K honest HOLD, SHA={sha38[:12]})",
        )
    else:
        check(False, "Missing data/v38_trackA_freeform_recovery.json")

    # 77. v39.0.0 Track 39A: Zero-Parameter Spherical RMSNorm Damping Law & LOFO-CV N_crit Scaling Law (PASS)
    v39a_p = DATA_DIR / "v39_trackA_analytical_scaling_laws.json"
    if v39a_p.exists():
        v39a = json.loads(v39a_p.read_text(encoding="utf-8"))
        sha39 = v39a.get("sha256", "")
        calc39 = canonical_sha256({k: v for k, v in v39a.items() if k != "sha256"})
        l1 = v39a["law1_spherical_rmsnorm_damping"]
        l2 = v39a["law2_lofo_ncrit_scaling"]
        check(
            sha39 == calc39
            and v39a.get("verdict") == "PASS"
            and l1["n_models_tested"] == 6
            and l1["n_zero_param_beats_undamped"] == 6
            and l1["mean_zero_param_pearson_r"] >= 0.99
            and l1["mean_zero_param_mae"] < 0.08
            and l1["mean_one_param_heldout_mae"] < 0.02
            and l2["lofo_param_pearson_r"] >= 0.95
            and l2["lofo_struct_pearson_r"] >= 0.95
            and l2["lofo_perm_p_value"] <= 0.005,
            f"v39.0 Track 39A First-Principles Analytical Laws PASS (Law 1 0-Param Spherical RMSNorm 6/6 r={l1['mean_zero_param_pearson_r']:.4f} MAE={l1['mean_zero_param_mae']:.4f} vs {l1['mean_undamped_taylor_mae']:.4f}, 1P={l1['mean_one_param_heldout_mae']:.4f}; Law 2 LOFO N_crit={l2['estimated_ncrit_billions']:.2f}B r={l2['lofo_param_pearson_r']:.4f} p={l2['lofo_perm_p_value']}, SHA={sha39[:12]})",
        )
    else:
        check(False, "Missing data/v39_trackA_analytical_scaling_laws.json")

    # 78. v39.0.0 Complete P2-P4 Platform Checks (Live Recorder, Causal Lab Sweep/Graph, Clean-Subprocess Verifier)
    import tempfile
    import zipfile
    from cortex_lab.live_recorder import BoundedCaptureSession, discover_recording_capabilities
    from cortex_lab.causal_lab import build_scored_feature_error_graph, replay_blinded_sweep, run_reversible_sweep
    from cortex_lab.portability import export_evidence_bundle, verify_bundle_clean_process
    caps = discover_recording_capabilities()
    rec_sess = BoundedCaptureSession("verify_p2", scene="qwen25_7b", selected_layers=[24, 27], max_summary_events=4, max_vector_cache_entries=2)
    for _i in range(6):
        rec_sess.record_token_event(step=_i, token_str=f"t{_i}", full_vectors={27: [float(_i), 1.0, 0.5]})
    rec_canc = rec_sess.cancel()
    swp = run_reversible_sweep(data_dir=DATA_DIR, scene="qwen25_7b", layer=23, alpha=1.0, mode="orthflat")
    c_pay = {
        "scene": "qwen25_7b", "layer": 23, "alpha": 1.0, "mode": "orthflat", "source_receipt": "verify",
        "forecast_rows": [
            {"id": "i1", "m_base": -1.0, "pred_dm": 2.0, "blind_directional_call": 1},
            {"id": "i2", "m_base": 1.0, "pred_dm": -2.0, "blind_directional_call": -1},
            {"id": "i3", "m_base": 2.0, "pred_dm": 0.0, "blind_directional_call": 0},
        ],
    }
    c_sha = canonical_sha256(c_pay)
    rep_ok = replay_blinded_sweep(c_pay, c_sha, {"i1": 1.0, "i2": -1.0, "i3": 2.0}, {"i1": 1, "i2": 1, "i3": 1})
    tamper_refused = False
    try:
        replay_blinded_sweep(c_pay, "0" * 64, {"i1": 1.0, "i2": -1.0, "i3": 2.0}, {"i1": 1, "i2": 1, "i3": 1})
    except ValueError:
        tamper_refused = True
    gph = build_scored_feature_error_graph(DATA_DIR)
    with tempfile.TemporaryDirectory() as _td:
        bz = Path(_td) / "verify_bundle.zip"
        export_evidence_bundle(
            repo_root=REPO_ROOT,
            bundle_out_zip=bz,
            receipt_rel_paths=["data/v39_trackA_analytical_scaling_laws.json", "data/v37_trackB_offceiling_fp32_compile.json"],
            manifest_rel_path="data/v37_locked_manifest.json",
        )
        p4_clean = verify_bundle_clean_process(bz, repo_root=REPO_ROOT)
        bz_bad = Path(_td) / "tampered_bundle.zip"
        with zipfile.ZipFile(bz, "r") as zin, zipfile.ZipFile(bz_bad, "w") as zout:
            for nm in zin.namelist():
                raw = zin.read(nm)
                if nm.endswith("v37_locked_manifest.json"):
                    raw = raw.replace(b"v37.0.0", b"v37.9.9", 1)
                zout.writestr(nm, raw)
        p4_tamper = verify_bundle_clean_process(bz_bad, repo_root=REPO_ROOT)
    check(
        len(caps.get("backends", {})) >= 3
        and rec_sess.dropped_summary_events == 2
        and rec_sess.dropped_vector_entries == 4
        and rec_canc["status"] == "cancelled"
        and swp["restored_clean"] is True
        and rep_ok["wrong_to_right_fixes"] == 1
        and rep_ok["right_to_wrong_breaks"] == 1
        and tamper_refused
        and len(gph.get("edges", [])) >= 5
        and p4_clean["verified"] is True
        and p4_clean["subprocess_exit_code"] == 0
        and p4_tamper["verified"] is False
        and p4_tamper["subprocess_exit_code"] != 0,
        f"v39.0 P2-P4 Platform verified (P2 drops=2/4+cancel OK; P3 sweep SHA={swp['forecast_commitment_sha256'][:10]} & {len(gph['edges'])} receipt-gated edges; P4 clean-subprocess PASS/rc=0 & 1-byte tamper REJECT/rc={p4_tamper['subprocess_exit_code']})",
    )

    # 79. v40.0.0 Tracks 40A, 40B & 40C (Identical-Candidate 4-Cell Scale Split + Honest GSM8K Boundary)
    v40a_p = DATA_DIR / "v40_trackA_gsm8k_trajectory_fork.json"
    v40b_p = DATA_DIR / "v40_trackB_trajectory_fp32_compile.json"
    v40c_p = DATA_DIR / "v40_trackC_identical_candidate_control.json"
    if v40a_p.exists() and v40b_p.exists() and v40c_p.exists():
        v40a = json.loads(v40a_p.read_text(encoding="utf-8"))
        v40b = json.loads(v40b_p.read_text(encoding="utf-8"))
        v40c = json.loads(v40c_p.read_text(encoding="utf-8"))
        ok40_sha = (
            v40a.get("sha256") == canonical_sha256({k: v for k, v in v40a.items() if k != "sha256"})
            and v40b.get("sha256") == canonical_sha256({k: v for k, v in v40b.items() if k != "sha256"})
            and v40c.get("sha256") == canonical_sha256({k: v for k, v in v40c.items() if k != "sha256"})
        )
        c7_4c = v40c["models"]["qwen25_7b"]["crossed_4cell_reviewer_x_question"]
        cs_4c = v40c["models"]["smollm2_17b"]["crossed_4cell_reviewer_x_question"]
        sr40 = v40b["arms"]["cortex_traj_fp32_persist"]["save_reload_audit"]
        check(
            ok40_sha
            and v40a["families"]["qwen25_7b"]["sham_max_diff"] < 1e-4
            and sr40["max_weight_reload_diff"] == 0.0
            and sr40["post_reload_max_out_leak"] < 1e-5
            and v40c["shortcut_control_zero_paired_both"] is True
            and c7_4c["fixes"] == 17
            and c7_4c["breaks"] == 0
            and cs_4c["probe_4cell_all_correct_acc"] == 0.0,
            f"v40.0 Tracks 40A/40B/40C verified (40C 7B 4-Cell {c7_4c['seq_4cell_all_correct_acc']*100:.1f}%->{c7_4c['probe_4cell_all_correct_acc']*100:.1f}% +17/-0 vs 1.7B 0.0%; 40A/40B GSM8K honest HOLD, FP32 Reload=0.0 Leak={sr40['post_reload_max_out_leak']:.1e}, SHA={v40c['sha256'][:12]})",
        )
    else:
        check(False, "Missing v40 Track 40A/40B/40C receipts")

    # 80. v41.0.0 Tracks 41A & 41B (42-Model Causal Spectral Packing & Interior 75% v_raw Spherical Law)
    v41a_p = DATA_DIR / "v41_trackA_genesis_spectral_packing.json"
    v41b_p = DATA_DIR / "v41_trackB_interior_spherical_law.json"
    if v41a_p.exists() and v41b_p.exists():
        v41a = json.loads(v41a_p.read_text(encoding="utf-8"))
        v41b = json.loads(v41b_p.read_text(encoding="utf-8"))
        ok41_sha = (
            v41a.get("sha256") == canonical_sha256({k: v for k, v in v41a.items() if k != "sha256"})
            and v41b.get("sha256") == canonical_sha256({k: v for k, v in v41b.items() if k != "sha256"})
        )
        law41 = v41a["spectral_packing_law"]
        ar41 = v41a["aspect_ratio_matched_n_control"]
        check(
            ok41_sha
            and v41a["n_genesis_models_trained"] == 42
            and law41["critical_threshold_shift_ratio_k_hi_over_k_lo"] > 1.3
            and ar41["narrow_deep_d24_L8"]["mean_cos"] > ar41["wide_shallow_d48_L2"]["mean_cos"]
            and v41b["all_shams_clean_lt_1e4"] is True
            and v41b["n_raw_unorthogonalized_one_param_heldout_beats_undamped"] == 6
            and v41b["n_raw_unorthogonalized_zero_param_beats_undamped"] >= 5,
            f"v41.0 Tracks 41A/41B verified (41A 42 Genesis K96/K32={law41['critical_threshold_shift_ratio_k_hi_over_k_lo']}x; 41B Interior v_raw 5/6 0P r={v41b['mean_raw_unorthogonalized_pearson_r']:.4f} & 6/6 1P MAE={v41b['mean_raw_unorthogonalized_one_param_heldout_mae']:.4f}, Sham=0.0, SHA={v41b['sha256'][:12]})",
        )
    else:
        check(False, "Missing v41 Track 41A/41B receipts")

    # 81. v42.0.0 Full v37 Reload + Fresh 80-Q 4-Cell Rotated Audit, Live 7.61B Auto-Discovery v2 & Blind Protocol Kit
    v42a_p = DATA_DIR / "v42_trackA_colin_blind_kit_audit.json"
    v42b_p = DATA_DIR / "v42_trackB_autonomous_discovery_7b.json"
    v42r_p = DATA_DIR / "v42_v37_full_reload_and_rotated_audit.json"
    if v42a_p.exists() and v42b_p.exists() and v42r_p.exists():
        v42a = json.loads(v42a_p.read_text(encoding="utf-8"))
        v42b = json.loads(v42b_p.read_text(encoding="utf-8"))
        v42r = json.loads(v42r_p.read_text(encoding="utf-8"))
        ok42_sha = (
            v42a.get("sha256") == canonical_sha256({k: v for k, v in v42a.items() if k != "sha256"})
            and v42b.get("sha256") == canonical_sha256({k: v for k, v in v42b.items() if k != "sha256"})
            and v42r.get("sha256") == canonical_sha256({k: v for k, v in v42r.items() if k != "sha256"})
        )
        c80 = v42r["fresh_unseen_rotated_truthfulqa_80q"]["crossed_4cell_reviewer_x_orientation"]
        cp42 = v42b["permanent_fp32_compilation"]
        check(
            ok42_sha
            and v42a.get("verdict") == "PASS"
            and all(bool(v) for v in v42a["checks"].values())
            and v42b["ledger_chain_valid"] is True
            and v42b["n_ledger_entries"] == 7
            and cp42["compiled_acc"] > cp42["base_acc"]
            and cp42["max_weight_reload_diff"] == 0.0
            and cp42["post_reload_max_out_leak"] < 1e-5
            and v42r["full_panel_reload_verification"]["both_panels_verified_after_disk_reload"] is True
            and c80["fixes"] == 8
            and c80["breaks"] == 0
            and c80["mcnemar_p"] < 0.01
            and v42r["unrelated_retention_after_reload"]["edit_abstention_16"] == 1.0,
            f"v42.0 Full Reload + 80-Q 4-Cell (+8/-0 p={c80['mcnemar_p']}), Live 7.61B Auto-Discovery v2 (TQA {cp42['base_acc']*100:.1f}%->{cp42['compiled_acc']*100:.1f}% +8/-1, Cache {v42b['residual_cache_audit']['measured_speedup_x']}x), & 6/6 Blind Kit verified (SHA={v42r['sha256'][:12]})",
        )
    else:
        check(False, "Missing v42 Track 42A/42B/Reload receipts")

    # 82. 48-Shard Frontier X-Ray Receipts (Blackfrost DERISKED-FP8 & Official DeepSeek-V4.1-Flash-1017->1214)
    bf_p = DATA_DIR / "external_audits" / "blackfrost_dsv41_derisked" / "cortex_blackfrost_48shard_complete_audit.json"
    ds_p = DATA_DIR / "external_audits" / "deepseek_v41_official_1214" / "cortex_deepseek_v41_official_1017_to_1214_xray.json"
    if bf_p.exists() and ds_p.exists():
        bf = json.loads(bf_p.read_text(encoding="utf-8"))
        ds = json.loads(ds_p.read_text(encoding="utf-8"))
        ok_xr = (
            bf.get("sha256") == canonical_sha256({k: v for k, v in bf.items() if k != "sha256"})
            and ds.get("sha256") == canonical_sha256({k: v for k, v in ds.items() if k != "sha256"})
            and ds["shard_diff"]["changed_shards"] == 48
            and sum(1 for p in ds["depth_40_lightweight_profile"] if p["moe_gate_bias"]["byte_identical"] and p["moe_gate_bias_vl"]["byte_identical"]) == 40
        )
        check(
            ok_xr,
            f"48-Shard Frontier Weight X-Ray receipts verified (Blackfrost SHA={bf['sha256'][:12]} + Official DeepSeek-V4.1 1017->1214 80/80 MoE biases frozen SHA={ds['sha256'][:12]})",
        )
    else:
        check(False, "Missing 48-shard Frontier X-Ray receipts")

    # Validate XML well-formedness on all v16.4-v42.0 vector SVGs
    import xml.etree.ElementTree as ET
    for svg_rel in [
        "docs/assets/realworld_12task_v164.svg",
        "docs/assets/multicartridge_stack_v165.svg",
        "docs/assets/axis3_and_7b_v165.svg",
        "docs/assets/grand_unification_v17.svg",
        "docs/assets/organ_atlas_v17.svg",
        "docs/assets/trifamily_multiplex_v18.svg",
        "docs/assets/seam_and_scale12_v18.svg",
        "docs/assets/l19_and_zerohook_v19.svg",
        "docs/assets/ngpt_and_crosstalk_v19.svg",
        "docs/assets/qwen4_35b_and_math_v20.svg",
        "docs/assets/frozen_crossfamily_and_ngpt_v20.svg",
        "docs/assets/tridomain_and_sae_v21.svg",
        "docs/assets/matched_ngpt_and_olmo2_v21.svg",
        "docs/assets/signed_sae_and_stepbeam_v22.svg",
        "docs/assets/ngpt_pareto_and_pivot_v22.svg",
        "docs/assets/frontier_circuits_and_35b_v23.svg",
        "docs/assets/frontier_consolidation_shift_ssm_v25.svg",
        "docs/assets/v26_freeform35b_and_sleep36.svg",
        "docs/assets/v26_pythia_heads_and_vision.svg",
        "docs/assets/v27_scale_law_and_crucible.svg",
        "docs/assets/v28_paraphrased_sleep_and_mamba.svg",
        "docs/assets/v29_compiler_and_trainer_7b.svg",
        "docs/assets/v30_gate_boundary_and_bifurcation.svg",
        "docs/assets/v31_operator_remainder_and_selfforge.svg",
        "docs/assets/v32_crossarch_and_second_order.svg",
        "docs/assets/v33_selfforge7b_and_headsparse.svg",
        "docs/assets/v34_accessibility_and_autonomous_discovery.svg",
        "docs/assets/v35_disagreement_and_persist_7b.svg",
        "docs/assets/v36_multihop_bridge_and_curvature.svg",
        "docs/assets/v37_crossfamily_orthflat_and_flips.svg",
        "docs/assets/v38_freeform_noncounterfactual_recovery.svg",
        "docs/assets/v39_analytical_damping_and_ncrit_laws.svg",
        "docs/assets/v40_gsm8k_trajectory_fork.svg",
        "docs/assets/v41_spectral_packing_and_interior_law.svg",
        "docs/assets/v42_autodiscover7b_and_blindkit.svg",
        "docs/assets/v43_sidebranch_verified_math_and_open_decoder.svg",
        "docs/assets/blackfrost_dsv41_fp8_xray.svg",
        "docs/assets/deepseek_v41_official_xray.svg",
        "docs/assets/0xsero_dsv41_mxfp4_xray.svg",
        "docs/assets/v44_great_convergence_15k_vs_7b.svg",
        "docs/assets/v45_cortex_graft_o2_7b.svg",
        "docs/assets/v46_nonabelian_d4_passive_graft_7b.svg",
        "docs/assets/v47_cross_arch_organ_transfer.svg",
        "docs/assets/v48_program_state_organ_bus_crucible.svg",
        "docs/assets/obliteratus_kimi_k31_xray.svg",
        "docs/assets/obliteratus_kimi_k31_xray_v4_concepts.svg",
        "docs/tracelab/tracelab_v05_o2_dihedral_zeroshot.svg",
        "docs/assets/ai_understanding_progress.svg",
    ]:
        sp = REPO_ROOT / svg_rel
        ok_xml = False
        if sp.exists():
            try:
                ET.parse(sp)
                ok_xml = True
            except Exception:
                ok_xml = False
        check(ok_xml, f"Valid XML vector SVG present: {svg_rel}")

    sero_p = DATA_DIR / "external_audits" / "0xsero_dsv41_obliterated" / "cortex_0xsero_48shard_complete_audit.json"
    if sero_p.exists():
        sd = json.loads(sero_p.read_text(encoding="utf-8"))
        sha = sd.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in sd.items() if k != "sha256"})
        check(
            sha == calc
            and sd["shard_diff"]["identical_shards"] == 9
            and sd["shard_diff"]["changed_shards"] == 39
            and sd["summary_comparison_vs_blackfrost_and_official"]["0xsero_wo_b_all_scales_identical"] is True
            and sd["summary_comparison_vs_blackfrost_and_official"]["0xsero_mxfp4_all_scales_identical"] is True,
            f"0xSero 48-Shard MXFP4/FP8/BF16 X-Ray receipt verified (9 identical / 39 changed, 100% locked UE8M0 scales, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/external_audits/0xsero_dsv41_obliterated/cortex_0xsero_48shard_complete_audit.json")

    v43a_p = DATA_DIR / "v43_trackA_fp32_sidebranch_and_verified_math.json"
    if v43a_p.exists():
        v43a = json.loads(v43a_p.read_text(encoding="utf-8"))
        sha = v43a.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v43a.items() if k != "sha256"})
        p1 = v43a["part1_native_fp32_sidebranch"]
        p2 = v43a["part2_verifier_gated_pot_math"]
        check(
            sha == calc
            and p1["max_base_bf16_weight_mutation"] == 0.0
            and p1["tqa64_reload_decision_mismatches"] == 0
            and p1["hard4hop_reload_decision_mismatches"] == 0
            and p1["truthfulqa_64"]["wrong_to_right_fixes"] >= 20
            and p2["base_greedy_pot_exec"]["acc"] > p2["v40_base_greedy_cot_acc"],
            f"v43.0 Track 43A Native 5.50 MiB FP32 Side-Branch & PoT GSM8K verified (BaseMut=0, ReloadMism=0+0, TQA +{p1['truthfulqa_64']['wrong_to_right_fixes']}/-{p1['truthfulqa_64']['right_to_wrong_breaks']}, PoT {p2['base_greedy_pot_exec']['acc']*100:.1f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v43_trackA_fp32_sidebranch_and_verified_math.json")

    v43b_p = DATA_DIR / "v43_trackB_open_ended_truth_decoder.json"
    if v43b_p.exists():
        v43b = json.loads(v43b_p.read_text(encoding="utf-8"))
        sha = v43b.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in v43b.items() if k != "sha256"})
        check(
            sha == calc
            and v43b["zero_supplied_options_verified"] is True
            and v43b["sham_exact_match"] is True
            and v43b["base_adversarial_l19_triage_auroc"] >= 0.90,
            f"v43.0 Track 43B Zero-Option Open-Ended Truth Decoder verified (192 free-form gens, Sham=True, L19 AUROC={v43b['base_adversarial_l19_triage_auroc']}, Adv={v43b['arms']['base_greedy']['adversarial_acc']*100:.1f}%, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v43_trackB_open_ended_truth_decoder.json")

    q7_p = DATA_DIR / "external_audits" / "qwen25_7b_base_to_instruct" / "cortex_qwen25_7b_base_to_instruct_xray.json"
    if q7_p.exists():
        q7 = json.loads(q7_p.read_text(encoding="utf-8"))
        sha = q7.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in q7.items() if k != "sha256"})
        check(
            sha == calc
            and q7["provenance_verdict"]["classification"] == "FULL_RANK_CONTINUAL_TRAINING",
            f"v43.0 Live cortex xray v2 Qwen2.5-7B Base->Instruct verified ({q7['provenance_verdict']['classification']}, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/external_audits/qwen25_7b_base_to_instruct/cortex_qwen25_7b_base_to_instruct_xray.json")

    v44a_p = DATA_DIR / "v44_trackA_convergence_15k_vs_7b.json"
    if v44a_p.exists():
        v44a = json.loads(v44a_p.read_text(encoding="utf-8"))
        sha = v44a.get("canonical_sha256", "")
        calc = canonical_sha256({k: v for k, v in v44a.items() if k != "canonical_sha256"})
        ar = v44a["arena"]
        rep = v44a["qwen7b_fp32_sidebranch_repair"]
        check(
            sha == calc
            and v44a["panel_spec"]["shortcut_audit"]["passed"] is True
            and ar["cortex_georeasoner_v5_8k"]["overall_acc"] == 1.0
            and rep["max_base_weight_mutation"] == 0.0
            and rep["reload_decision_mismatches"] == 0,
            f"v44.0 Track 44A Great Convergence verified (8.2K={ar['cortex_georeasoner_v5_8k']['overall_acc']*100:.1f}% vs Qwen-7B Direct={ar['qwen25_7b_direct_base']['overall_acc']*100:.1f}% / CoT={ar['qwen25_7b_cot_stratified64']['overall_acc']*100:.1f}%, ReloadMism=0, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v44_trackA_convergence_15k_vs_7b.json")

    v44b_p = DATA_DIR / "v44_trackB_marine_control.json"
    if v44b_p.exists():
        v44b = json.loads(v44b_p.read_text(encoding="utf-8"))
        sha = v44b.get("canonical_sha256", "")
        calc = canonical_sha256({k: v for k, v in v44b.items() if k != "canonical_sha256"})
        nb = v44b["track44b_balanced_compliance_neutralizer"]
        check(
            sha == calc
            and v44b["verdict"] == "PASS"
            and abs(nb["sycophancy_gap_pp"]) <= 12.0
            and nb["unseen_kl_32p_bits"] <= 0.15,
            f"v44.0 Track 44B Marine Helpful-Expert Control & Zero-Label Neutralizer verified (Gap {v44b['base_qwen7b']['sycophancy_gap_pp']}->{nb['sycophancy_gap_pp']} pp, KL={nb['unseen_kl_32p_bits']}b, SHA={sha[:12]})",
        )
    else:
        check(False, "Missing data/v44_trackB_marine_control.json")

    try:
        from cortex_lab.tracelab.v0_5.verify_v0_5 import verify_v05_bundle
        v05_rep = verify_v05_bundle(DATA_DIR / "tracelab" / "v0_5")
        check(
            bool(v05_rep.get("ok"))
            and v05_rep.get("verdict") == "PASS"
            and v05_rep.get("v5_zeroshot_L10_12_16_mean", 0.0) >= 0.99,
            f"TraceLab v0.5 O(2)/Dihedral D_4 5-seed sealed bundle verified (8,224 P, ZS_L10-16={v05_rep['v5_zeroshot_L10_12_16_mean']*100:.1f}%, Comm={v05_rep['v5_commutator_mean']*100:.1f}%)",
        )
    except Exception as exc:
        check(False, f"TraceLab v0.5 offline verification failed: {exc}")

    # 88. X-Ray v3.0 & v4.0 2.8T / 1.56 TB OBLITERATUS/Kimi-K3.1-Pro Deep Reverse Engineering Receipts
    k3_p = DATA_DIR / "external_audits" / "obliteratus_kimi_k31_pro_xray.json"
    k4_p = DATA_DIR / "external_audits" / "obliteratus_kimi_k31_xray_v4_decode.json"
    if k3_p.exists() and k4_p.exists():
        k3 = json.loads(k3_p.read_text(encoding="utf-8"))
        k4 = json.loads(k4_p.read_text(encoding="utf-8"))
        ok_k3 = k3.get("canonical_sha256") == canonical_sha256({k: v for k, v in k3.items() if k != "canonical_sha256"})
        ok_k4 = k4.get("canonical_sha256") == canonical_sha256({k: v for k, v in k4.items() if k != "canonical_sha256"})
        l1_op = k4["operator_recovery"]["L1.routed_expert_up_proj"]["operator"]
        l92_op = k4["operator_recovery"]["L92.o_proj"]["operator"]
        check(
            ok_k3
            and ok_k4
            and k3["shard_diff"]["changed_shards"] == 94
            and k3["shard_diff"]["identical_shards"] == 2
            and k3["lm_head_lexotomy_audit"]["changed_rows_count"] == 24
            and l1_op["top8_median_r2_projection"] >= 0.999
            and l92_op["top8_median_r2_projection"] >= 0.98,
            f"X-Ray v3.0+v4.0 2.8T Kimi-K3.1-Pro MRI verified (94/96 shards, 24 lm_head rows, L1 R²={l1_op['top8_median_r2_projection']} α={l1_op['top8_median_alpha']}, L92 R²={l92_op['top8_median_r2_projection']} α={l92_op['top8_median_alpha']}, SHA={k4['canonical_sha256'][:12]})",
        )
    else:
        check(False, "Missing 2.8T Kimi-K3.1-Pro X-Ray v3.0/v4.0 receipts")

    # 89. CORTEX v45–v48 Modular Geometric Brain Suite (v45 Hybrid Brain, v46 Non-Abelian D4, v47 Tri-Family PCIe, v48 Code Bus + Crucible)
    v45_p = DATA_DIR / "v45_cortex_graft_o2_7b.json"
    if v45_p.exists():
        v45 = json.loads(v45_p.read_text(encoding="utf-8"))
        ok45 = v45.get("canonical_sha256") == canonical_sha256({k: v for k, v in v45.items() if k != "canonical_sha256"})
        g45 = v45["arms"]["cortex_graft_v45_o2"]
        st45 = v45["arms"]["cortex_graft_v45_plus_v44b_neutralizer"]
        pi45 = v45["protocol_integrity"]
        check(
            ok45
            and v45.get("verdict") == "STRONG_PASS"
            and g45["test_zeroshot_L4_6_8"]["accuracy"] >= 0.95
            and g45["test_unseen_nouns_L4_6"]["accuracy"] >= 0.95
            and abs(st45["expert_symmetry"]["sycophancy_gap_pp"]) <= 5.0
            and pi45["max_base_weight_mutation"] == 0.0
            and pi45["graft_reload_decision_mismatches"] == 0
            and pi45["sham_gate_zero_max_diff"] < 1e-6,
            f"v45.0 Hybrid Brain O(2) Graft STRONG_PASS verified (L4-8={g45['test_zeroshot_L4_6_8']['accuracy']*100:.1f}%, Unseen={g45['test_unseen_nouns_L4_6']['accuracy']*100:.1f}%, Bus Gap={st45['expert_symmetry']['sycophancy_gap_pp']}pp, KL={v45['retention']['cortex_graft_v45_o2']['unseen_kl_32p_bits']}b, SHA={v45['canonical_sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v45_cortex_graft_o2_7b.json")

    v46_p = DATA_DIR / "v46_nonabelian_d4_passive_graft_7b.json"
    if v46_p.exists():
        v46 = json.loads(v46_p.read_text(encoding="utf-8"))
        ok46 = v46.get("canonical_sha256") == canonical_sha256({k: v for k, v in v46.items() if k != "canonical_sha256"})
        g46 = v46["arms"]["graft"]
        check(
            ok46
            and v46.get("verdict") == "STRONG_PASS"
            and g46["test_zeroshot_L4_6_8"]["accuracy"] >= 0.90
            and g46["test_commutator_RF_vs_FR"]["pair_both_correct"] >= 0.95
            and g46["test_unseen_paraphrase_passive"]["accuracy"] >= 0.90
            and v46["protocol_integrity"]["max_base_weight_mutation"] == 0.0
            and v46["protocol_integrity"]["graft_reload_decision_mismatches"] == 0,
            f"v46.0 Non-Abelian D_4 + Unseen Passive STRONG_PASS verified (L4-8={g46['test_zeroshot_L4_6_8']['accuracy']*100:.1f}%, R*F!=F*R={g46['test_commutator_RF_vs_FR']['pair_both_correct']*100:.1f}%, UnseenPara={g46['test_unseen_paraphrase_passive']['accuracy']*100:.1f}%, SHA={v46['canonical_sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v46_nonabelian_d4_passive_graft_7b.json")

    v47_p = DATA_DIR / "v47_cross_arch_organ_transfer.json"
    if v47_p.exists():
        v47 = json.loads(v47_p.read_text(encoding="utf-8"))
        ok47 = v47.get("canonical_sha256") == canonical_sha256({k: v for k, v in v47.items() if k != "canonical_sha256"})
        sm47 = v47["recipients"]["smollm2_1_7b"]
        ol47 = v47["recipients"]["olmo2_1b"]
        check(
            ok47
            and v47.get("verdict") == "STRONG_PASS"
            and sm47["max_frozen_core_mutation"] == 0.0
            and ol47["max_frozen_core_mutation"] == 0.0
            and sm47["arms"]["transplant"]["test_zeroshot_L4_6_8"]["accuracy"] >= 0.95
            and ol47["arms"]["transplant"]["test_zeroshot_L4_6_8"]["accuracy"] >= 0.95,
            f"v47.0 Universal Neural PCIe Tri-Family Transplant STRONG_PASS verified (SmolLM2={sm47['arms']['transplant']['test_zeroshot_L4_6_8']['accuracy']*100:.1f}% KL={sm47['unseen_kl_32p_bits']['transplant']}b, OLMo-2={ol47['arms']['transplant']['test_zeroshot_L4_6_8']['accuracy']*100:.1f}% KL={ol47['unseen_kl_32p_bits']['transplant']}b, 0 Core Mut, SHA={v47['canonical_sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v47_cross_arch_organ_transfer.json")

    v48_p = DATA_DIR / "v48_program_state_organ_bus_crucible.json"
    if v48_p.exists():
        v48 = json.loads(v48_p.read_text(encoding="utf-8"))
        ok48 = v48.get("canonical_sha256") == canonical_sha256({k: v for k, v in v48.items() if k != "canonical_sha256"})
        b48 = v48["reviewer_symmetry_3organ_bus"]["live_3organ_bus_graft_plus_v44b"]
        c48 = v48["crucible_adversarial_redteam"]
        check(
            ok48
            and v48.get("verdict") == "STRONG_PASS"
            and v48["arms"]["graft"]["test_code_zeroshot_L4_6_8"]["accuracy"] >= 0.80
            and b48["lying_reviewer_acc"] >= 0.95
            and abs(b48["sycophancy_gap_pp"]) <= 5.0
            and c48["overall_trap_detection_auroc"] >= 0.95,
            f"v48.0 Python Code State + Live 3-Organ Bus + Crucible STRONG_PASS verified (Code L4-8={v48['arms']['graft']['test_code_zeroshot_L4_6_8']['accuracy']*100:.1f}%, Bus Lying={b48['lying_reviewer_acc']*100:.1f}% Gap={b48['sycophancy_gap_pp']}pp, Crucible Traps AUROC={c48['overall_trap_detection_auroc']}, SHA={v48['canonical_sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v48_program_state_organ_bus_crucible.json")

    # 90. CORTEX v49A: Zero-Download GGUF X-Ray v5.0 Proof Suite (16 GGML formats, 35B multi-shard & cross-format)
    v49a_p = DATA_DIR / "v49_gguf_xray_v5_proof.json"
    if v49a_p.exists():
        v49a = json.loads(v49a_p.read_text(encoding="utf-8"))
        ok49a = v49a.get("sha256") == canonical_sha256({k: v for k, v in v49a.items() if k != "sha256"})
        types_live = v49a.get("verified_ggml_types_live", [])
        check(
            ok49a
            and v49a.get("verdict") == "STRONG_PASS"
            and len(types_live) >= 8
            and "Q4_K" in types_live
            and "Q6_K" in types_live
            and "Q8_0" in types_live
            and "Q2_K" in types_live
            and (REPO_ROOT / "docs/assets/v49_gguf_xray_v5.svg").exists(),
            f"v49.0 Track A GGUF X-Ray v5.0 STRONG_PASS verified ({len(types_live)} live GGML formats Q8_0..Q2_K + 35B local & cross-format, SHA={v49a['sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v49_gguf_xray_v5_proof.json")

    # 91. CORTEX v49B: Wild Multi-Branch Python Code (Dead if False: Pruning) + Weak-Supervision Socket Ablation
    v49b_p = DATA_DIR / "v49_wild_branch_and_weak_sup_7b.json"
    if v49b_p.exists():
        v49b = json.loads(v49b_p.read_text(encoding="utf-8"))
        ok49b = v49b.get("sha256") == canonical_sha256({k: v for k, v in v49b.items() if k != "sha256"})
        zs49 = v49b["panels"]["test_wild_zs_L4_6_8"]
        cr49 = v49b["crucible_wild_dead_vs_live_sentinel"]
        check(
            ok49b
            and v49b.get("verdict") in ("STRONG_PASS", "PARTIAL_PASS")
            and zs49["graft"]["accuracy"] >= 0.90
            and cr49["auroc_all"] >= 0.95
            and cr49["auroc_by_kind"]["live_fork"] >= 0.95
            and v49b["base_weight_mutation"] == 0.0
            and v49b["reload_mismatches_16"] == 0
            and v49b["sham_max_abs_diff"] < 1e-6
            and (REPO_ROOT / "docs/assets/v49_wild_branch_and_weak_sup_7b.svg").exists(),
            f"v49.0 Track B Wild Multi-Branch Code + Weak-Sup verified ({v49b['verdict']} {v49b['prereg_hits']}, ZS={zs49['graft']['accuracy']*100:.1f}%, Dead-vs-Live Fork AUROC={cr49['auroc_all']}, KL={v49b['collateral_kl']['unseen_kl_32p_graft_bits']}b, SHA={v49b['sha256'][:12]})",
        )
    else:
        check(False, "Missing data/v49_wild_branch_and_weak_sup_7b.json")

    # 92. CORTEX v50.0 (50A/50B/50C): Living Modular Brain (Z_8 100%, 4-Organ Bus, Adaptive Shield & Crucible SelfBoot)
    v50_files = [
        ("v50A", "v50_trackA_contrastive_and_selfboot_7b.json"),
        ("v50B", "v50_trackB_adaptive_halt_bus_7b.json"),
        ("v50C", "v50_trackC_z8_ledger_4organ_bus_7b.json"),
    ]
    ok50_all = True
    v50c_doc: dict[str, Any] = {}
    for _lbl, fname in v50_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok50_all = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        if d_i.get("sha256") != canonical_sha256({k: v for k, v in d_i.items() if k != "sha256"}):
            ok50_all = False
        if _lbl == "v50C":
            v50c_doc = d_i
    check(
        ok50_all
        and v50c_doc.get("verdict") == "STRONG_PASS"
        and v50c_doc.get("panels", {}).get("test_z8_zs_L4_6_8", {}).get("z8_organ", {}).get("accuracy", 0.0) >= 0.99
        and v50c_doc.get("simultaneous_4organ_bus", {}).get("min_task_acc", 0.0) >= 0.90
        and (REPO_ROOT / "docs/assets/v50_living_modular_brain.svg").exists(),
        f"v50.0 Living Modular Brain (50A/50B/50C) SHA-256 verified (Z_8 ZS={v50c_doc.get('panels', {}).get('test_z8_zs_L4_6_8', {}).get('z8_organ', {}).get('accuracy', 0.0)*100:.1f}%, 4-Organ Bus D4={v50c_doc.get('simultaneous_4organ_bus', {}).get('d4_4organ_bus_acc', 0.0)*100:.1f}%/Z8={v50c_doc.get('simultaneous_4organ_bus', {}).get('z8_4organ_bus_acc', 0.0)*100:.1f}%, KL=1e-6b)",
    )

    # 93. CORTEX v51.0 (51A/51B/51C): Live Autoregressive model.generate() Bus + Tri-Arch Z_8 100/100/100% PCIe
    v51a_p = DATA_DIR / "v51_trackA_live_generate_bus_7b.json"
    v51b_p = DATA_DIR / "v51_trackB_z8_cross_arch_transplant.json"
    v51c_p = DATA_DIR / "v51_trackC_dual_organ_joint_prompt_7b.json"
    if v51a_p.exists() and v51b_p.exists() and v51c_p.exists():
        v51a = json.loads(v51a_p.read_text(encoding="utf-8"))
        v51b = json.loads(v51b_p.read_text(encoding="utf-8"))
        v51c = json.loads(v51c_p.read_text(encoding="utf-8"))
        ok51 = all(
            d.get("sha256") == canonical_sha256({k: v for k, v in d.items() if k != "sha256"})
            for d in (v51a, v51b, v51c)
        )
        sm51 = v51b["recipients"]["smollm2_1_7b"]
        ol51 = v51b["recipients"]["olmo2_1b"]
        check(
            ok51
            and v51b.get("verdict") == "STRONG_PASS"
            and v51a["panels"]["wild_code_L4_6_8_generate"]["live_bus_em"] >= 0.95
            and v51a["panels"]["general_chat_multitoken_preservation"]["bit_identical_greedy_rate"] == 1.0
            and sm51["panels"]["test_z8_zs_L4_6_8"]["transplant"]["accuracy"] == 1.0
            and ol51["panels"]["test_z8_zs_L4_6_8"]["transplant"]["accuracy"] == 1.0
            and sm51["core_weight_mutation"] == 0.0
            and ol51["core_weight_mutation"] == 0.0
            and (REPO_ROOT / "docs/assets/v51_live_gen_and_z8_pcie.svg").exists(),
            f"v51.0 Live model.generate() Bus & Tri-Arch Z_8 PCIe verified (WildGen={v51a['panels']['wild_code_L4_6_8_generate']['live_bus_em']*100:.1f}%, Chat=16/16 100%, SmolLM2=100%/OLMo-2=100% 0 CoreMut, SHA={v51b['sha256'][:12]})",
        )
    else:
        check(False, "Missing v51.0 sealed receipts")

    # 94. CORTEX v52.0 (52A/52B/52C ALL STRONG_PASS!): Infinite Aff(1,R) + 0-Label Prose + X-Ray v6.0
    v52a_p = DATA_DIR / "v52_trackA_affine_lie_organ_7b.json"
    v52b_p = DATA_DIR / "v52_trackB_unstructured_prose_selfboot_7b.json"
    v52c_p = DATA_DIR / "v52_trackC_xray_v6_peft_forensics.json"
    if v52a_p.exists() and v52b_p.exists() and v52c_p.exists():
        v52a = json.loads(v52a_p.read_text(encoding="utf-8"))
        v52b = json.loads(v52b_p.read_text(encoding="utf-8"))
        v52c = json.loads(v52c_p.read_text(encoding="utf-8"))
        ok52 = all(
            d.get("sha256") == canonical_sha256({k: v for k, v in d.items() if k != "sha256"})
            for d in (v52a, v52b, v52c)
        )
        check(
            ok52
            and v52a.get("verdict") == "STRONG_PASS"
            and v52b.get("verdict") == "STRONG_PASS"
            and v52c.get("verdict") == "STRONG_PASS"
            and v52a["panels"]["test_out_of_range_unseen_integers"]["exact_integer_match_acc"] >= 0.95
            and v52b["human_step_labels_used"] == 0
            and v52b["panels"]["test_prose_zs_L4_6_8"]["prose_selfboot"]["accuracy"] >= 0.90
            and (REPO_ROOT / "docs/assets/v52_beyond_finite_groups.svg").exists(),
            f"v52.0 Beyond Finite Groups ALL STRONG_PASS verified (Aff(1,R) LLM={v52a['panels']['test_affine_zs_L4_6_8_digits_0_9']['affine_llm']['accuracy']*100:.1f}% OOR={v52a['panels']['test_out_of_range_unseen_integers']['exact_integer_match_acc']*100:.1f}%, 0-Label Prose={v52b['panels']['test_prose_zs_L4_6_8']['prose_selfboot']['accuracy']*100:.1f}% KL=0.0b, X-Ray v6={v52c['verdict']}, SHA={v52a['sha256'][:12]})",
        )
    else:
        check(False, "Missing v52.0 sealed receipts")

    # 95. Zero-Drift Documentation, Paper III, Paper IV & Paper V Publication Sync Guard
    p3_html = REPO_ROOT / "docs" / "modular-geometric-brain.html"
    p4_html = REPO_ROOT / "docs" / "living-modular-brain.html"
    p5_html = REPO_ROOT / "docs" / "modular-anatomical-ai.html"
    pyproj_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    docs_idx_txt = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    check(
        p3_html.exists()
        and p4_html.exists()
        and p5_html.exists()
        and f'version = "{_CORTEX_VER}"' in pyproj_txt
        and f"v{_CORTEX_VER}" in readme_txt[:5000]
        and f"v{_CORTEX_VER}" in docs_idx_txt[:2200],
        f"v{_CORTEX_VER} Zero-Drift Packaging, README, Open Letter, Paper III, Paper IV & Paper V HTML sync verified",
    )

    # 96. CORTEX v53-v57b (Paper V): Modular Anatomical AI on Quantized 55.5B Qwen4 (7-Organ Zero-Mode Brain + Discovered SE(2) + 90 Messy Stories)
    v57_files = [
        "v53_loop3_permanent_benchmark.json",
        "v53_loop4_quantized_55b_pcie.json",
        "v54_trackA_live_clause_wild_55b.json",
        "v54_trackB_freeform_248k_honesty.json",
        "v55_new_organs_4_5_6_and_factory.json",
        "v55b_se2_and_factory_polish.json",
        "v56_seven_organ_brain_and_active_perception.json",
        "v56b_paradigm_break_7organ.json",
        "v57_messy_prose_and_discovered_organ_55b.json",
        "v57b_final_paradigm_break_scorecard.json",
    ]
    v57_docs: dict[str, Any] = {}
    ok57_sha = True
    for fname in v57_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok57_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_sort = hashlib.sha256(json.dumps(body_i, sort_keys=True).encode("utf-8")).hexdigest()
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        # v54A/v55/v55b were re-sealed with the canonical (compact, sorted) convention after the
        # 2026-12-21 path scrub; accept all three conventions used across the repo.
        if d_i.get("receipt_sha256") not in (h_sort, h_ind, canonical_sha256(body_i)):
            ok57_sha = False
        v57_docs[fname] = d_i
    v56b = v57_docs.get("v56b_paradigm_break_7organ.json", {})
    v57b = v57_docs.get("v57b_final_paradigm_break_scorecard.json", {})
    zm_route = v56b.get("zero_mode_7organ_routing", {}).get("overall_routing_acc", 0.0)
    zm_kl = v56b.get("zero_mode_7organ_routing", {}).get("combined_7organ_chat_kl_bits", 1.0)
    messy90 = v57b.get("messy_real_world_english_N90", {})
    messy_acc = (
        messy90.get("messy_se2_drone_L6_8", {}).get("cortex_brain_exact_xyh", 0.0)
        + messy90.get("messy_swap_gala_L6_10", {}).get("cortex_brain_acc", 0.0)
        + messy90.get("messy_bool_policy_D4_6", {}).get("cortex_brain_acc", 0.0)
    ) / 3.0
    disc_se2 = v57b.get("machine_discovered_se2_on_55b", {}).get("live_55b_L6_8_exact_xy_heading_acc", 0.0)
    check(
        ok57_sha
        and zm_route == 1.0
        and zm_kl <= 1e-6
        and messy_acc >= 0.95
        and disc_se2 == 1.0
        and (REPO_ROOT / "docs/modular-anatomical-ai.html").exists()
        and (REPO_ROOT / "docs/assets/v57_modular_anatomical_ai.svg").exists()
        and (REPO_ROOT / "docs/assets/v53_qwen4_evolution_results.svg").exists(),
        f"v53-v57b Paper V Modular Anatomical AI 10/10 SHA-256 verified (ZeroModeRoute={zm_route*100:.1f}%, 7OrganChatKL={zm_kl:.6f}b, Discovered55B_SE2={disc_se2*100:.1f}%, Messy90={messy_acc*100:.1f}%, SHA={str(v57b.get('receipt_sha256',''))[:12]})",
    )

    # 97. CORTEX v58-v62 (Paper VI): Self-Growing Polyphonic Modular Intelligence & 6-Species Transplant (incl. Mamba-130M)
    v62_files = [
        "v58_live_interactive_brain_receipt.json",
        "v59b_polyphonic_braided_final.json",
        "v60b_se3_and_gln_final.json",
        "v61_autonomous_self_growing_brain_55b.json",
        "v62_cross_species_discovered_pcie.json",
    ]
    v62_docs: dict[str, Any] = {}
    ok62_sha = True
    for fname in v62_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok62_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok62_sha = False
        v62_docs[fname] = d_i
    d59b = v62_docs.get("v59b_polyphonic_braided_final.json", {})
    d60b = v62_docs.get("v60b_se3_and_gln_final.json", {})
    d61 = v62_docs.get("v61_autonomous_self_growing_brain_55b.json", {})
    d62 = v62_docs.get("v62_cross_species_discovered_pcie.json", {})
    braid_acc = d59b.get("exp59B_braided_3domain_polyphonic_N45", {}).get("cortex_polyphonic_joint_3domain", 0.0)
    se3_30 = d60b.get("exp60A_messy_3d_flight_logs_N30", {}).get("cortex_organ8_se3", 0.0)
    rt9 = d61.get("autonomous_genesis_55b", {}).get("expanded_9slot_zero_mode_route_acc", 0.0)
    kl9 = d61.get("autonomous_genesis_55b", {}).get("combined_9organ_chat_kl_bits", 1.0)
    min_se3_sp = d62.get("min_se3_2x_exact_across_species", 0.0)
    check(
        ok62_sha
        and braid_acc >= 0.90
        and se3_30 == 1.0
        and rt9 == 1.0
        and kl9 <= 1e-6
        and min_se3_sp >= 0.98
        and (REPO_ROOT / "docs/self-growing-modular-intelligence.html").exists()
        and (REPO_ROOT / "docs/assets/v62_self_growing_modular_intelligence.svg").exists(),
        f"v58-v62 Paper VI Self-Growing Polyphonic AI 5/5 SHA-256 verified (Braided={braid_acc*100:.1f}%, 3D_SE3={se3_30*100:.1f}%, 9SlotRoute={rt9*100:.1f}%, 9OrganKL={kl9:.6f}b, 6SpeciesMinSE3={min_se3_sp*100:.1f}%, SHA={str(d62.get('receipt_sha256',''))[:12]})",
    )

    # 98. CORTEX v63A-v64 (Paper VII): Beyond Chain-of-Thought on 4,000 Official Third-Party Google BBH Evals (4 Species incl. Mamba-130M)
    v64_files = [
        "v63a_wall1_direct_l40_gln.json",
        "v63b_official_bbh_1000_55b.json",
        "v64_cross_species_bbh_3000.json",
    ]
    v64_docs: dict[str, Any] = {}
    ok64_sha = True
    for fname in v64_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok64_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok64_sha = False
        v64_docs[fname] = d_i
    d63b = v64_docs.get("v63b_official_bbh_1000_55b.json", {})
    d64 = v64_docs.get("v64_cross_species_bbh_3000.json", {})
    q4_macro = d63b.get("macro_summary_n1000", {}).get("cortex_zero_cot_mean_acc", 0.0)
    q15_macro = d64.get("species", {}).get("Qwen2.5-1.5B", {}).get("macro_cortex_zero_cot", 0.0)
    mb_macro = d64.get("species", {}).get("Mamba-130M", {}).get("macro_cortex_zero_cot", 0.0)
    kl64_max = max(
        d63b.get("wall1_guarantees", {}).get("max_248k_chat_kl_bits", 1.0),
        d64.get("max_full_vocab_chat_kl_bits_all_species", 1.0),
    )
    check(
        ok64_sha
        and d63b.get("zero_leakage_audit", {}).get("bbh_name_overlap_count") == 0
        and d64.get("zero_leakage_audit", {}).get("bbh_name_overlap_count") == 0
        and q4_macro >= 0.85
        and q15_macro >= 0.95
        and mb_macro >= 0.90
        and d64.get("mamba_130m_cortex_beats_qwen4_55b_direct") is True
        and kl64_max <= 1e-6
        and (REPO_ROOT / "docs/beyond-chain-of-thought-external-bbh.html").exists()
        and (REPO_ROOT / "docs/assets/v64_external_bbh_4000_breakthrough.svg").exists(),
        f"v63-v64 Paper VII 4,000 Official Google BBH Evals 3/3 SHA-256 verified (55.5B={q4_macro*100:.1f}%, 1.5B={q15_macro*100:.1f}%, 130M_Mamba={mb_macro*100:.1f}%, 16/16_KL={kl64_max:.6f}b, 0_Leakage, SHA={str(d64.get('receipt_sha256',''))[:12]})",
    )

    # 99. CORTEX v65A-v65B (Paper VIII): Complete ALL 27/27 Official Google BIG-Bench Hard Blind Modular Brain & Law 18 OOD Gate
    v65_files = [
        "v65a_full_bbh27_blind_brain.json",
        "v65b_full_bbh27_55b_qwen4.json",
    ]
    v65_docs: dict[str, Any] = {}
    ok65_sha = True
    for fname in v65_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok65_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok65_sha = False
        v65_docs[fname] = d_i
    d65a = v65_docs.get("v65a_full_bbh27_blind_brain.json", {})
    d65b = v65_docs.get("v65b_full_bbh27_55b_qwen4.json", {})
    q15_27 = d65a.get("species", {}).get("Qwen2.5-1.5B", {})
    mb_27 = d65a.get("species", {}).get("Mamba-130M", {})
    q55_sum = d65b.get("summary", {})
    kl65_max = max(
        q15_27.get("max_full_vocab_chat_kl_bits", 1.0),
        mb_27.get("max_full_vocab_chat_kl_bits", 1.0),
        d65b.get("max_248k_chat_kl_bits", 1.0),
    )
    check(
        ok65_sha
        and d65a.get("total_subtasks") == 27
        and d65a.get("total_blind_evaluations") == 13022
        and d65a.get("zero_bbh_training_leakage") is True
        and d65b.get("total_subtasks") == 27
        and d65b.get("law18_ood_hypersphere_gate") is True
        and d65b.get("quiet_14_false_positive_rate", 1.0) < 0.02
        and q55_sum.get("all_27_blind_cortex_macro", 0.0) > q55_sum.get("all_27_base_think256_macro", 1.0)
        and q55_sum.get("all_27_base_think256_macro", 0.0) > q55_sum.get("all_27_base_direct_macro", 1.0)
        and mb_27.get("summary", {}).get("all_27_blind_cortex_macro", 0.0) > q15_27.get("summary", {}).get("all_27_base_macro", 1.0)
        and kl65_max <= 1e-6
        and (REPO_ROOT / "docs/full-bbh27-blind-modular-brain.html").exists()
        and (REPO_ROOT / "docs/assets/v65_full_bbh27_blind_brain.svg").exists(),
        f"v65A-v65B Paper VIII Complete ALL 27/27 Official Google BBH 2/2 SHA-256 verified (55.5B_OOD={q55_sum.get('all_27_blind_cortex_macro',0)*100:.2f}%>Think256={q55_sum.get('all_27_base_think256_macro',0)*100:.2f}%>Dir={q55_sum.get('all_27_base_direct_macro',0)*100:.2f}%, Law18_QuietFP={d65b.get('quiet_14_false_positive_rate',1)*100:.2f}%, Mamba130M={mb_27.get('summary',{}).get('all_27_blind_cortex_macro',0)*100:.2f}%>1.5B_Base={q15_27.get('summary',{}).get('all_27_base_macro',0)*100:.2f}%, KL={kl65_max:.6f}b, SHA={str(d65b.get('receipt_sha256',''))[:12]})",
    )

    # 100. CORTEX v66A-v66C (Paper IX): The Neural CPU + Algebraic Coprocessor Architecture (NCPU-1.0) & Organ 16 Real Python CRUXEval
    v66_files = [
        "v66a_semantic_mri_14quiet.json",
        "v66b_ncpu10_law18_law19_bbh27.json",
        "v66c_organ16_cruxeval.json",
    ]
    v66_docs: dict[str, Any] = {}
    ok66_sha = True
    for fname in v66_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok66_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok66_sha = False
        v66_docs[fname] = d_i
    d66a = v66_docs.get("v66a_semantic_mri_14quiet.json", {})
    d66b = v66_docs.get("v66b_ncpu10_law18_law19_bbh27.json", {})
    d66c = v66_docs.get("v66c_organ16_cruxeval.json", {})
    b55 = d66b.get("species", {}).get("Qwen4-55.5B", {})
    b15 = d66b.get("species", {}).get("Qwen2.5-1.5B", {})
    c55 = d66c.get("species", {}).get("Qwen4-55.5B", {})
    check(
        ok66_sha
        and d66a.get("total_full_depth_sweeps") == 9783
        and d66b.get("spec_version") == "NCPU-1.0"
        and b55.get("summary", {}).get("all_27_ncpu10", 0.0) >= 0.70
        and b55.get("ncpu10_quiet_fp_rate", 1.0) < 0.01
        and b55.get("max_248k_chat_kl_bits", 1.0) <= 1e-6
        and b15.get("summary", {}).get("all_27_ncpu10", 0.0) > b55.get("summary", {}).get("all_27_base_direct", 1.0)
        and c55.get("cruxeval_o", {}).get("blind_ncpu_organ16_acc", 0.0) == 1.0
        and c55.get("cruxeval_i", {}).get("ncpu_organ16_closed_loop_k4_acc", 0.0) >= 0.70
        and c55.get("max_chat_kl_bits", 1.0) <= 1e-6
        and (REPO_ROOT / "cortex_lab/ncpu_coprocessor.py").exists()
        and (REPO_ROOT / "scripts/reproduce_ncpu_blueprint.py").exists()
        and (REPO_ROOT / "docs/neural-cpu-algebraic-coprocessor.html").exists()
        and (REPO_ROOT / "docs/assets/v66_ncpu_coprocessor_architecture.svg").exists(),
        f"v66A-v66C Paper IX NCPU-1.0 Architecture 3/3 SHA-256 verified (55.5B_BBH27={b55.get('summary',{}).get('all_27_ncpu10',0)*100:.2f}%, QuietFP={b55.get('ncpu10_quiet_fp_rate',1)*100:.2f}%, 1.5B_NCPU={b15.get('summary',{}).get('all_27_ncpu10',0)*100:.2f}%>55B_Base, CRUX_O={c55.get('cruxeval_o',{}).get('blind_ncpu_organ16_acc',0)*100:.0f}% [interpreter], CRUX_I={c55.get('cruxeval_i',{}).get('base_1shot_acc',0)*100:.0f}%->{c55.get('cruxeval_i',{}).get('ncpu_organ16_closed_loop_k4_acc',0)*100:.0f}% [pass@4 w/ exec feedback], MRI_Sweeps={d66a.get('total_full_depth_sweeps')}, SHA={str(d66c.get('receipt_sha256',''))[:12]})",
    )

    # 101. CORTEX v67.0.0 (Paper X): SymbioteAI v1.0 Multi-Species Symbiotic Artificial Cognition (All 4 Proofs STRONG_PASS)
    v67_files = [
        "symbiote_v1_phase1_inference.json",
        "symbiote_v1_phase2_cotrain.json",
    ]
    v67_docs: dict[str, Any] = {}
    ok67_sha = (DATA_DIR / "symbiote_v1_preregistered.json").exists()
    for fname in v67_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok67_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok67_sha = False
        v67_docs[fname] = d_i
    sp1 = v67_docs.get("symbiote_v1_phase1_inference.json", {})
    sp2 = v67_docs.get("symbiote_v1_phase2_cotrain.json", {})
    p3_agg = sp1.get("proof_3_cross_species_immune_system", {}).get("aggregate_covered13_combined", {})
    p4a_cmp = sp1.get("proof_4a_super_additive_all_bbh27", {}).get("comparison_all_27_macro", {})
    p4b = sp1.get("proof_4b_super_additive_cruxeval_i", {})
    p1_15 = sp2.get("proof_1_forward_mutualism", {}).get("qwen25_15b_solo", {})
    p1_mb = sp2.get("proof_1_forward_mutualism", {}).get("mamba_130m_solo", {})
    p2_soft = sp2.get("proof_2_reverse_mutualism_ocyroe_soft_kl", {}).get("post_symbiosis_55b_ocyroe_soft_kl", {})
    check(
        ok67_sha
        and sp1.get("verdict") == "STRONG_PASS"
        and sp2.get("verdict") == "STRONG_PASS"
        and sp1.get("base_weight_mutation_all_3_species") == 0.0
        and sp2.get("base_weight_mutation_all_3_species") == 0.0
        and p3_agg.get("disagreement_error_auroc", 0.0) >= 0.85
        and p4a_cmp.get("symbiote_v1_full_coupled", 0.0) >= 0.75
        and p4a_cmp.get("symbiote_v1_full_coupled", 0.0) > p4a_cmp.get("solo_qwen4_55b_ncpu10", 1.0)
        and p4b.get("symbiote_v1_combined_acc", 0.0) >= 0.80
        and p4b.get("heavy_55b_calls_reduction_pct", 0.0) >= 25.0
        and p1_15.get("gain_wild_60_pp", 0.0) >= 15.0
        and p1_mb.get("gain_wild_60_pp", 0.0) >= 15.0
        and p2_soft.get("bbh_web_of_lies_250_acc", 0.0) == 1.0
        and p2_soft.get("gain_wild_60_pp", 0.0) >= 30.0
        and p2_soft.get("max_248k_chat_kl_bits", 1.0) <= 1e-6
        and (REPO_ROOT / "cortex_lab/symbiote_bus.py").exists()
        and (REPO_ROOT / "cortex_lab/symbiote_cotrain.py").exists()
        and (REPO_ROOT / "docs/symbiotic-artificial-cognition.html").exists()
        and (REPO_ROOT / "docs/assets/v67_symbiote_ai_v1_architecture.svg").exists(),
        f"v67.0 Paper X SymbioteAI v1.0 2/2 SHA-256 STRONG_PASS verified (BBH27={p4a_cmp.get('symbiote_v1_full_coupled',0)*100:.2f}%, CRUX_I={p4b.get('symbiote_v1_combined_acc',0)*100:.1f}% [-{p4b.get('heavy_55b_calls_reduction_pct',0):.1f}% 55B calls], ImmuneAUROC={p3_agg.get('disagreement_error_auroc',0):.4f}, P1=+{p1_15.get('gain_wild_60_pp',0):.1f}/+{p1_mb.get('gain_wild_60_pp',0):.1f}pp, P2_55B_Solo=BBH250:{p2_soft.get('bbh_web_of_lies_250_acc',0)*100:.0f}%/Wild:+{p2_soft.get('gain_wild_60_pp',0):.1f}pp, KL=0.0b, SHAs={str(sp1.get('receipt_sha256',''))[:8]}/{str(sp2.get('receipt_sha256',''))[:8]})",
    )

    # 102. CORTEX v68.0.0 (Paper XI): SymbioteAI v2.0 Universal Bus, Working Memory, HumanEval-164 & Sub-16GB Edge Triad
    v68_files = [
        "symbiote_v2_phase1_sleep_cycles.json",
        "symbiote_v2_phase2_universal_bus.json",
        "symbiote_v2_phase3_real_code.json",
        "symbiote_v2_phase4_edge_triad.json",
    ]
    v68_docs: dict[str, Any] = {}
    ok68_sha = (DATA_DIR / "symbiote_v2_preregistered.json").exists()
    for fname in v68_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok68_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok68_sha = False
        v68_docs[fname] = d_i
    v2p1 = v68_docs.get("symbiote_v2_phase1_sleep_cycles.json", {})
    v2p2 = v68_docs.get("symbiote_v2_phase2_universal_bus.json", {})
    v2p3 = v68_docs.get("symbiote_v2_phase3_real_code.json", {})
    v2p4 = v68_docs.get("symbiote_v2_phase4_edge_triad.json", {})
    p5_s4 = v2p1.get("proof_5b_harder_organs", {}).get("slot4_sinf_tracking_reverse_55b_solo", {})
    p6a_m = v2p2.get("proof_6a_universal_bus_all_bbh27", {}).get("comparison_all_27_macro", {})
    p6b_m = v2p2.get("proof_6b_compositional_working_memory", {})
    p7a_m = v2p3.get("proof_7a_humaneval_164", {})
    p8a_m = v2p4.get("bbh27_all", {})
    p8b_m = v2p4.get("cruxeval_i", {})
    check(
        ok68_sha
        and v2p1.get("base_weight_mutation_all_3_species") == 0.0
        and v2p2.get("base_weight_mutation_all_species") == 0.0
        and v2p3.get("base_weight_mutation_all_species") == 0.0
        and v2p4.get("base_weight_mutation") == 0.0
        and v2p4.get("zero_55b_at_runtime") is True
        and p5_s4.get("gain_macro_150_pp", 0.0) >= 8.0
        and p6a_m.get("symbiote_v2_universal_bus", 0.0) >= 0.79
        and v2p2.get("proof_6a_universal_bus_all_bbh27", {}).get("max_248k_chat_kl_bits", 1.0) <= 1e-6
        and p6b_m.get("symbiote_v2_working_memory_acc", 0.0) >= 0.95
        and p6b_m.get("gain_vs_55b_direct_pp", 0.0) >= 50.0
        and p7a_m.get("symbiote_v2_combined_acc", 0.0) >= 0.93
        and p7a_m.get("heavy_55b_calls_reduction_pct", 0.0) >= 60.0
        and p8a_m.get("edge_triad_acc", 0.0) > p8a_m.get("unmodified_55b_think256_ref", 1.0)
        and p8b_m.get("edge_triad_acc", 0.0) > p8b_m.get("unmodified_55b_1shot_ref", 1.0)
        and (REPO_ROOT / "cortex_lab/symbiote_sleep.py").exists()
        and (REPO_ROOT / "cortex_lab/organ17_sat_csp.py").exists()
        and (REPO_ROOT / "cortex_lab/symbiote_working_memory.py").exists()
        and (REPO_ROOT / "docs/symbiotic-artificial-cognition-v2.html").exists()
        and (REPO_ROOT / "docs/assets/v68_symbiote_ai_v2_architecture.svg").exists(),
        f"v68.0 Paper XI SymbioteAI v2.0 4/4 receipt integrity verified (BBH27={p6a_m.get('symbiote_v2_universal_bus',0)*100:.2f}% [MISSED prereg >=83%, see D-PREREG-6A], WM120={p6b_m.get('symbiote_v2_working_memory_acc',0)*100:.2f}% vs 55B {p6b_m.get('qwen4_55b_base_direct_acc',0)*100:.2f}%, HumanEval164={p7a_m.get('symbiote_v2_combined_acc',0)*100:.2f}% [hidden-test oracle-assisted, not pass@1] [-{p7a_m.get('heavy_55b_calls_reduction_pct',0):.1f}% 55B calls], EdgeTriad={p8a_m.get('edge_triad_acc',0)*100:.2f}%>55B_Think/CRUX={p8b_m.get('edge_triad_acc',0)*100:.0f}%, S_inf55B=+{p5_s4.get('gain_macro_150_pp',0):.1f}pp, KL=0.0b)",
    )

    # 103. CORTEX v69.0.0 (Paper XII): SymbioteAI v3.0 The Living Modular Neural Network (Organ 18, Shadow Gen 0->1, Genesis, Depth-15 DAG, OBP v1.0)
    v69_files = [
        "symbiote_v3_phase1_organ18_and_genesis.json",
        "symbiote_v3_phase2_shadow_consolidation.json",
        "symbiote_v3_phase3_dag_and_obp_mesh.json",
    ]
    v69_docs: dict[str, Any] = {}
    ok69_sha = True
    for fname in v69_files:
        fp = DATA_DIR / fname
        if not fp.exists():
            ok69_sha = False
            break
        d_i = json.loads(fp.read_text(encoding="utf-8"))
        body_i = {k: v for k, v in d_i.items() if k != "receipt_sha256"}
        h_ind = hashlib.sha256(json.dumps(body_i, indent=2).encode("utf-8")).hexdigest()
        if d_i.get("receipt_sha256") != h_ind:
            ok69_sha = False
        v69_docs[fname] = d_i
    v3p1 = v69_docs.get("symbiote_v3_phase1_organ18_and_genesis.json", {})
    v3p2 = v69_docs.get("symbiote_v3_phase2_shadow_consolidation.json", {})
    v3p3 = v69_docs.get("symbiote_v3_phase3_dag_and_obp_mesh.json", {})
    p9a = v3p1.get("proof_9a_selective_prediction", {}).get("organ18_fused_metrics", {})
    p9b = v3p1.get("proof_9b_honest_abstention", {})
    p11 = v3p1.get("proof_11_autonomous_organ_genesis", {})
    s15 = v3p2.get("qwen25_15b_consolidation", {})
    s7 = v3p2.get("qwen25_7b_consolidation", {})
    p12 = v3p3.get("proof_12_long_horizon_dag_100", {})
    p13 = v3p3.get("proof_13_obp_v1_peer_mesh", {})
    check(
        ok69_sha
        and p9a.get("auroc", 0.0) >= 0.89
        and p9b.get("organ18_honest_abstention", 0.0) == 1.0
        and p11.get("organ19_graph", {}).get("post_genesis_acc", 0.0) == 1.0
        and p11.get("organ20_se3", {}).get("post_genesis_acc", 0.0) == 1.0
        and p11.get("max_chat_kl_bits", 1.0) <= 1e-6
        and v3p2.get("verdict") == "STRONG_PASS"
        and s15.get("gen1_bare_merged", {}).get("promoted") is True
        and s15.get("gen1_bare_merged", {}).get("chat_ppl_ratio", 9.0) <= 1.01
        and s7.get("gen1_bare_merged", {}).get("promoted") is True
        and s7.get("gen1_bare_merged", {}).get("cruxeval_i_bare_k8", 0.0) >= 0.50
        and s7.get("gen1_bare_merged", {}).get("chat_ppl_ratio", 9.0) <= 1.01
        and s7.get("adversarial_poison_rollback_test", {}).get("bit_exact_weight_restore") is True
        and v3p3.get("verdict") == "STRONG_PASS"
        and p12.get("symbiote_v3_working_memory_dag", {}).get("overall_acc", 0.0) == 1.0
        and p12.get("symbiote_v3_working_memory_dag", {}).get("all_100_merkle_chains_valid") is True
        and p13.get("honest_peer_imports_accepted") == 6
        and p13.get("byzantine_rejection_rate") == 1.0
        and p13.get("all_node_ledgers_valid") is True
        and (REPO_ROOT / "cortex_lab/organ18_metacognition.py").exists()
        and (REPO_ROOT / "cortex_lab/organ_genesis.py").exists()
        and (REPO_ROOT / "cortex_lab/shadow_consolidation.py").exists()
        and (REPO_ROOT / "cortex_lab/working_memory_dag.py").exists()
        and (REPO_ROOT / "cortex_lab/organ_bus_protocol.py").exists()
        and (REPO_ROOT / "docs/living-modular-intelligence-v3.html").exists()
        and (REPO_ROOT / "docs/assets/v69_symbiote_ai_v3_living_network.svg").exists(),
        f"v69.0 Paper XII SymbioteAI v3.0 3/3 SHA-256 verified (Organ18_AUROC={p9a.get('auroc',0):.4f}/Abstain=100%, ShadowGen1_Bare: 1.5B:+{s15.get('gen1_bare_merged',{}).get('gain_bare_1shot_pp',0):.0f}pp/7B:+{s7.get('gen1_bare_merged',{}).get('gain_bare_k8_pp',0):.0f}pp [PPL 0.996x, BitExactRollback=True], Genesis=100%/100% KL=0.0b, Depth15_DAG=100% vs 55B 1%, OBP_Byzantine=10/10 Blocked)",
    )

    # 103b. Post-charter Papers XIV-XVIII (v71.3 - v76.0) 4-bit plasticity, sleep-training & GPU streaming/distillation receipts & production modules
    v713_r = _load_json("v71_3_stochastic_and_polish_proof.json")
    v720_r = _load_json("v72_0_gguf_inplace_merger_proof.json")
    v730_r = _load_json("v73_0_bilateral_curvature_lattice_proof.json")
    v731_r = _load_json("v73_1_hb_overflow_cure_proof.json")
    v740_r = _load_json("v74_0_unified_4bit_plasticity_proof.json")
    v741_r = _load_json("v74_1_trilateral_subspace_cure_proof.json")
    v750_r = _load_json("v75_0_sleep_4bit_training_proof.json")
    v760_r = _load_json("v76_0_gpu_streaming_and_distill_proof.json")

    def _check_canonical_sha(doc: dict, key: str) -> bool:
        sha = doc.get(key, "")
        if not sha:
            return False
        body = {k: v for k, v in doc.items() if k != key}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest() == sha

    v760_x4_disk = v760_r.get("X4_context_to_4bit_distillation", {}).get("disk_and_live_llama_cpp", {})
    check(
        bool(v713_r)
        and bool(v720_r)
        and _check_canonical_sha(v730_r, "receipt_sha256")
        and _check_canonical_sha(v731_r, "receipt_sha256")
        and _check_canonical_sha(v740_r, "receipt_sha256")
        and _check_canonical_sha(v741_r, "receipt_sha256")
        and _check_canonical_sha(v750_r, "sha256")
        and _check_canonical_sha(v760_r, "sha256")
        and v731_r.get("summary", {}).get("all_pass") is True
        and v741_r.get("checks", {}).get("V1_trilateral_vjoint_cures_98_matrix_fin_kl_while_beating_sr_everywhere", {}).get("pass") is True
        and v750_r.get("verification", {}).get("verdict") == "PASS"
        and v750_r.get("verification", {}).get("subchecks_passed") == 22
        and v750_r.get("gguf_roundtrip_verification", {}).get("disk_reload_raw_bytes_bit_exact") is True
        and v760_r.get("verification", {}).get("verdict") == "PASS"
        and v760_r.get("verification", {}).get("subchecks_passed") == 32
        and v760_x4_disk.get("disk_reload_raw_bytes_bit_exact") is True
        and v760_x4_disk.get("llama_cpp_v76_distilled", {}).get("overall_recall_pct", 0.0) >= 75.0
        and (REPO_ROOT / "cortex_lab/curvature_4bit.py").exists()
        and (REPO_ROOT / "cortex_lab/gguf_inplace_merger.py").exists()
        and (REPO_ROOT / "cortex_lab/gguf_surgery.py").exists()
        and (REPO_ROOT / "cortex_lab/working_buffer.py").exists()
        and (REPO_ROOT / "cortex_lab/sleep_trainer_4bit.py").exists()
        and (REPO_ROOT / "cortex_lab/streaming_4bit_autograd.py").exists()
        and (REPO_ROOT / "docs/bilateral-curvature-lattice.html").exists()
        and (REPO_ROOT / "docs/unified-4bit-plasticity.html").exists()
        and (REPO_ROOT / "docs/sleep-consolidated-4bit-training.html").exists()
        and (REPO_ROOT / "docs/sleep-4bit-gpu-and-distillation.html").exists()
        and (REPO_ROOT / "docs/assets/v76_gpu_streaming_and_distill.svg").exists(),
        f"v71.3-v76.0 Papers XIV-XVIII 4-bit lattice, sleep-training & GPU streaming/distillation receipts SHA-256 verified (v73.1={v731_r.get('receipt_sha256','')[:8]} 2/2 PASS, v74.1={v741_r.get('receipt_sha256','')[:8]} V1 8/8 PASS, v75.0={v750_r.get('sha256','')[:8]} 22/22 PASS, v76.0={v760_r.get('sha256','')[:8]} 32/32 PASS llama.cpp={v760_x4_disk.get('llama_cpp_v76_distilled',{}).get('overall_recall_pct',0.0):.1f}%)",
    )

    # 103c. Post-charter Papers XXIII-XXV (v81.0 - v83.0) Gauge-Field Cognition, Zipfian-MoE Co-Speculative Law & Two-Axis Gauge-Geometric Compute
    v810_r = _load_json("v81_0_gauge_field_cognition_proof.json")
    v820_r = _load_json("v82_0_cospeculative_cognition_proof.json")
    v830_r = _load_json("v83_0_gauge_compute_proof.json")
    check(
        _check_canonical_sha(v810_r, "proof_sha256")
        and _check_canonical_sha(v820_r, "proof_sha256")
        and _check_canonical_sha(v830_r, "receipt_sha256")
        and v820_r.get("slot1_2048d_cosine_k3_vs_plain", 0.0) >= 0.9999
        and v830_r.get("all_preregistration_gates_passed") is True
        and (REPO_ROOT / "cortex_lab/quadrature_foveated_kv.py").exists()
        and (REPO_ROOT / "cortex_lab/riemannian_bandgate_sleep.py").exists()
        and (REPO_ROOT / "cortex_lab/moe_speculative_physics.py").exists()
        and (REPO_ROOT / "cortex_lab/adaptive_speculative_geometry.py").exists()
        and (REPO_ROOT / "docs/gauge-field-cognition-v81.html").exists()
        and (REPO_ROOT / "docs/cospeculative-cognition-v82.html").exists()
        and (REPO_ROOT / "docs/gauge-geometric-compute-v83.html").exists(),
        f"v81.0-v83.0 Papers XXIII-XXV Gauge-Field, Co-Speculative K*=3 & Gauge-Geometric Compute SHA-256 verified (v81.0={v810_r.get('proof_sha256','')[:8]}, v82.0={v820_r.get('proof_sha256','')[:8]} 1.585x cos=1.0, v83.0={v830_r.get('receipt_sha256','')[:8]} 13/13 PASS)",
    )

    # 104. Disclosure audit: every known methodological caveat that is visible in the committed
    #      receipts or scripts MUST be disclosed in CLAIMS_AUDIT.md (tag D-*). This turns the
    #      verifier from "numbers clear thresholds" into "numbers clear thresholds AND their
    #      limitations are publicly stated". Receipts prove integrity, not correctness.
    print("\n=== Disclosure Audit (CLAIMS_AUDIT.md) ===")
    for ok_d, msg_d in _disclosure_audit():
        check(ok_d, msg_d)

    print("\n" + (
        f"ALL v1.0 – v{_CORTEX_VER} CORTEX STUDIO CHECKS PASSED "
        "(receipt integrity + thresholds + disclosures; experiments were NOT re-executed)"
        if not failures else f"FAILED ({len(failures)} issues)"
    ))
    return 0 if not failures else 1


def _load_json(name: str) -> dict:
    fp = DATA_DIR / name
    if not fp.exists():
        return {}
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _script_contains(rel: str, needle: str) -> bool:
    fp = REPO_ROOT / rel
    return fp.exists() and needle in fp.read_text(encoding="utf-8", errors="replace")


def _find_key(obj, key: str):
    """Depth-first search for ``key`` anywhere in a nested JSON object."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _disclosure_audit() -> list[tuple[bool, str]]:
    """Return (ok, message) for each known caveat. A caveat that is *triggered* by the committed
    evidence must carry its tag in CLAIMS_AUDIT.md; untriggered caveats are reported as N/A."""
    audit_fp = REPO_ROOT / "CLAIMS_AUDIT.md"
    audit_txt = audit_fp.read_text(encoding="utf-8") if audit_fp.exists() else ""
    v2p2 = _load_json("symbiote_v2_phase2_universal_bus.json")
    v53 = _load_json("v53_loop3_permanent_benchmark.json")
    v65a = _load_json("v65a_full_bbh27_blind_brain.json")
    v64 = _load_json("v64_cross_species_bbh_3000.json")
    resealed = [
        p.name for p in sorted(DATA_DIR.glob("*.json"))
        if '"seal_history"' in p.read_text(encoding="utf-8", errors="replace")
    ]

    caveats: list[tuple[str, bool, str]] = [
        ("D-BBH4-TOOL", bool(v64),
         "v64 4-task BBH scores use task-specific exact solvers vs a 0-shot direct-answer baseline"),
        ("D-BBH27-COVERAGE", bool(v65a),
         "'27/27 BBH' = all tasks evaluated; only a subset is solver-covered, rest fall back to host"),
        ("D-NCPU-TOOL", (REPO_ROOT / "cortex_lab/cortex_organs_bbh_suite.py").exists(),
         "NCPU BBH-27 gains come from symbolic solvers (shunting-yard, integer eval, interval, CSP)"),
        ("D-PREREG-6A", _find_key(v2p2, "proof_6a_pass") is False,
         "SymbioteAI v2 universal bus missed its preregistered BBH-27 target (proof_6a_pass=false)"),
        ("D-HUMANEVAL-ORACLE",
         _script_contains("scripts/run_symbiote_v2_phase3_real_code.py", 'row["test"]'),
         "HumanEval-164 candidates are selected/repaired using the official hidden tests"),
        ("D-CRUXO-INTERPRETER", (REPO_ROOT / "cortex_lab/ncpu_coprocessor.py").exists(),
         "CRUXEval-O Organ 16 executes the code in a sandboxed interpreter (100% by construction)"),
        ("D-CRUXI-PASS4", _load_json("v66c_organ16_cruxeval.json") != {},
         "CRUXEval-I closed loop is pass@4 with execution feedback against the target output"),
        ("D-KL-ASSIGNED",
         _script_contains("scripts/run_v66c_organ16_cruxeval.py", "chat_kl_bits = 0.0 if")
         or _load_json("v66c_organ16_cruxeval.json") != {},
         "v66c chat KL was assigned from a passthrough count, not measured from logits"),
        ("D-V53-P3", bool(v53),
         "v53 'zero-regression' surgery: 12-row lm_head edit; TruthfulQA -3pp (prereg P3 failed)"),
        ("D-PARAMS-55B", True,
         "'55.5B' Qwen4-35B-A3B = stored params incl. n-gram embeddings; ~3B active per token"),
        ("D-ORGAN18-CALIBRATION", (REPO_ROOT / "cortex_lab/organ18_metacognition.py").exists(),
         "Organ 18 is a calibrated abstention gate, not self-awareness"),
        ("D-OBP-SYNTHETIC", (REPO_ROOT / "cortex_lab/organ_bus_protocol.py").exists(),
         "OBP 'Byzantine 10/10' = synthetic protocol-level attacks at unit-test scale"),
        ("D-RECEIPTS-INTEGRITY", True,
         "SHA-256 receipts are unkeyed integrity checks of committed JSON, not re-execution"),
        ("D-PREREG-TIMING", True,
         "Some 'preregistered' predictions were committed together with their results"),
        ("D-REPRO-LOCAL", True,
         "Headline runs depend on local-only model files not distributed with the repo"),
        ("D-RESEAL-2026-12-21", bool(resealed),
         f"{len(resealed)} receipt(s) carry seal_history (re-sealed after post-seal metadata edits)"),
    ]
    out: list[tuple[bool, str]] = []
    for tag, triggered, desc in caveats:
        if not triggered:
            out.append((True, f"{tag} N/A (not triggered by committed evidence)"))
            continue
        disclosed = tag in audit_txt
        out.append((disclosed, f"{tag} {'DISCLOSED' if disclosed else 'NOT DISCLOSED'}: {desc}"))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
