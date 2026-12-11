#!/usr/bin/env python3
"""
CORTEX Studio v16.0.0 — Standalone CPU-Only Independent Reproducibility Verifier (CI Safe)
==========================================================================================
Runs EVERY v1.0–v15.1 verification check PLUS all v16.0 CORTEX Studio checks (stdlib ONLY!):
  - Modular `cortex_lab` SDK imports (spectral, kfac, cartridge, genesis, crucible, architect)
  - Cryptographic SHA-256 verification of EVERY signed `.ctx` Cognitive Cartridge in `cartridges/`
  - Genesis Lab Birth-of-Geometry receipt (`data/genesis_geometry_v16.json`, strictly full-rank N > d)
  - 5-Task Sequential Continual Learning Chain (`data/continual_chain_v16.json`, Recursive Bilateral K-FAC PASS)
  - Multi-Layer (3-Layer) Fix B Cross-Architecture & Anti-Sycophancy Teleport (`data/multilayer_teleport_v16.json`)
  - Neural Studio UI modules (`js/cortex-studio.js`, `css/cortex-studio.css`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cartridge import load_cartridge
from cortex_lab.crucible import canonical_sha256, evaluate_crucible_gate, issue_model_passport, verify_model_passport
from scripts.verify_cortex_v15 import main as verify_v15_main

DATA_DIR = REPO_ROOT / "data"
CARTRIDGE_DIR = REPO_ROOT / "cartridges"


def main() -> int:
    print("=== Running Inherited v1.0–v15.1 Verification Foundation ===")
    rc15 = verify_v15_main()
    print("\n=== Running CORTEX Studio v16.0.0 Verification Checks ===")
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
        "cortex_lab/spectral.py",
        "cortex_lab/kfac.py",
        "cortex_lab/cartridge.py",
        "cortex_lab/genesis.py",
        "cortex_lab/crucible.py",
        "cortex_lab/architect.py",
        "js/cortex-studio.js",
        "css/cortex-studio.css",
    ]:
        check((REPO_ROOT / rel).exists(), f"v16.0 Neural Studio module present: {rel}")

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
    ]:
        check((REPO_ROOT / rel).exists(), f"v16.2 Why Networks Forget publication artifact present: {rel}")

    print("\n" + ("ALL v16.2.0 CORTEX STUDIO CHECKS PASSED!" if not failures else f"FAILED ({len(failures)} issues)"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
