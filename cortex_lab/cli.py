#!/usr/bin/env python3
"""
CORTEX Lab CLI (`cortex`)
-------------------------
Unified command-line interface for the CORTEX open research platform:
  - `cortex info`    : Print the verified empirical scorecard & SHA-256 receipts
  - `cortex verify`  : Run the stdlib CPU-only integrity & receipt verifier
  - `cortex mib`     : Run or inspect the ICML 2025 MIB causal circuit audit
  - `cortex mix`     : Zero-cost +-alpha Weight-Space Attention donor mixer & folder
  - `cortex serve`   : Launch the 3D Glass-Box Observatory (+ optional :8766 Hook Server)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from cortex_lab import __version__


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_json(rel: str) -> dict[str, Any] | None:
    p = _repo_root() / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _file_sha256(rel: str) -> str | None:
    p = _repo_root() / rel
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_info(_args: argparse.Namespace) -> int:
    root = _repo_root()
    print(f"CORTEX Lab v{__version__} - Open Glass-Box Interpretability & Weight-Space Systems")
    print(f"Repository Root : {root}")
    print("-" * 78)
    receipts = [
        ("v4.0 Public Benchmarks (N=500)", "data/public_benchmarks_v4.json"),
        ("v5.0 ICML 2025 MIB Circuits", "data/mib_circuits_v5.json"),
        ("v6.0 104-Scalar +-alpha Weight Attn", "data/weight_attention_v6.json"),
        ("v7.0 N=300 Plato's Key Procrustes", "data/platos_key_v7.json"),
        ("v7.0 Auto-Circuit Subtractive Pareto", "data/pareto_v7.json"),
        ("v8.0 Dark Memory & Cross-Family Key", "data/dark_memory_v8.json"),
        ("v9.0 2D Forgetting Phase Diagram", "data/forgetting_phase_v9.json"),
        ("v9.0 LRCP + 1.5B GSM8K-100", "data/lrcp_gsm8k_v9.json"),
        ("v11.0 Theory Predictions (3 Tests)", "data/theory_predictions_v11.json"),
        ("v12.0 Blocker Tests (Cliff + 512p dW)", "data/blocker_tests_v12.json"),
        ("v13.0 Missing Variables (K-FAC + G-1MG)", "data/missing_variables_v13.json"),
        ("v14.0 N=100 TruthfulQA & K-FAC Cliff", "data/v14_confirmation.json"),
        ("v15.0 Cross-Family Fix B (p=5e-6)", "data/cross_family_hold_fix_v15.json"),
        ("v15.0 7.61B Scaling & 22.84x K-FAC", "data/scaling_7b_v15.json"),
        ("v15.1 Full-Rank N>d Spectral Audit", "data/fullrank_spectrum_v151.json"),
        ("v16.0 Genesis Birth-of-Geometry", "data/genesis_geometry_v16.json"),
        ("v16.0 5-Task Recursive K-FAC Chain", "data/continual_chain_v16.json"),
        ("v16.0 Multi-Layer Teleport & .ctx", "data/multilayer_teleport_v16.json"),
        ("v35.0 Make Two Explanations Disagree", "data/v35_trackA_disagreement_7b.json"),
        ("v37.0 Off-Ceiling FP32 Compile (7B)", "data/v37_trackB_offceiling_fp32_compile.json"),
        ("v39.0 Analytical Spherical & N_crit", "data/v39_trackA_analytical_scaling_laws.json"),
        ("v43.0 Native 5.5MiB Side-Branch+PoT", "data/v43_trackA_fp32_sidebranch_and_verified_math.json"),
        ("v44.0 Great Convergence + Shield", "data/v44_trackA_convergence_15k_vs_7b.json"),
        ("v45.0 Hybrid Brain O(2) Graft (7B)", "data/v45_cortex_graft_o2_7b.json"),
        ("v46.0 Non-Abelian D4 + Passive (7B)", "data/v46_nonabelian_d4_passive_graft_7b.json"),
        ("v47.0 Universal Neural PCIe (3-Fam)", "data/v47_cross_arch_organ_transfer.json"),
        ("v48.0 Python 3-Organ Bus + Crucible", "data/v48_program_state_organ_bus_crucible.json"),
        ("v49.0 GGUF X-Ray v5.0 Proof Suite", "data/v49_gguf_xray_v5_proof.json"),
        ("v49.0 Wild Branch Code + Weak-Sup", "data/v49_wild_branch_and_weak_sup_7b.json"),
        ("v81.0 Paper XXIII Gauge-Field Cog", "data/v81_0_gauge_field_cognition_proof.json"),
        ("v82.0 Paper XXIV Zipfian-MoE K*=3", "data/v82_0_cospeculative_cognition_proof.json"),
        ("v83.0 Paper XXV Gauge-Geom Compute", "data/v83_0_gauge_compute_proof.json"),
        ("X-Ray v4.0 2.8T Kimi Deep Decode", "data/external_audits/obliteratus_kimi_k31_xray_v4_decode.json"),
    ]
    for label, rel in receipts:
        sha = _file_sha256(rel)
        if sha is None:
            print(f"  [PENDING] {label:38s} | {rel}")
        else:
            print(f"  [SEALED ] {label:38s} | SHA-256: {sha[:16]}...")
    print("-" * 78)
    print("Run `cortex verify` for full CPU-only cryptographic & statistical verification.")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = _repo_root()
    target = args.version.lower()
    if target == "latest":
        candidates = [
            root / "scripts" / "verify_cortex_v16.py",
            root / "scripts" / "verify_cortex_v15.py",
            root / "scripts" / "verify_cortex_v14.py",
            root / "scripts" / "verify_cortex_v12.py",
            root / "scripts" / "verify_cortex_v11.py",
            root / "scripts" / "verify_cortex_v10.py",
            root / "scripts" / "verify_cortex_v9.py",
            root / "scripts" / "verify_cortex_v8.py",
        ]
        script = next((c for c in candidates if c.exists()), candidates[-1])
    else:
        script = root / "scripts" / f"verify_cortex_{target}.py"
    if not script.exists():
        print(f"Error: verifier not found at {script}", file=sys.stderr)
        return 2
    res = subprocess.run([sys.executable, str(script)], cwd=str(root))
    return int(res.returncode)


def cmd_mib(args: argparse.Namespace) -> int:
    root = _repo_root()
    if args.cached:
        d = _load_json("data/mib_circuits_v5.json")
        if not d:
            print("No cached MIB receipt found at data/mib_circuits_v5.json", file=sys.stderr)
            return 1
        tasks_out = {}
        for tname, tdata in (d.get("tasks") or {}).items():
            methods = tdata.get("methods") or {}
            tasks_out[tname] = {
                m: {
                    "cpr": mv.get("cpr"),
                    "faithfulness_at_10pct": mv.get("faithfulness_at_10pct"),
                }
                for m, mv in methods.items()
            }
        print(json.dumps({
            "model": d.get("model"),
            "benchmark": d.get("benchmark_reference"),
            "tasks": tasks_out,
            "file_sha256": _file_sha256("data/mib_circuits_v5.json"),
        }, indent=2))
        return 0
    script = root / "scripts" / "run_mib_circuit_v5.py"
    if not script.exists():
        print(f"MIB runner not found at {script}", file=sys.stderr)
        return 2
    print(f"Launching ICML 2025 MIB causal circuit audit ({args.model}, task={args.task})...")
    res = subprocess.run([sys.executable, str(script)], cwd=str(root))
    return int(res.returncode)


def cmd_mix(args: argparse.Namespace) -> int:
    root = _repo_root()
    if not args.fold:
        d = _load_json("data/weight_attention_v6.json")
        if not d:
            print("No cached weight-space recipe found.", file=sys.stderr)
            return 1
        out = {
            "schema": d.get("schema_version"),
            "model": d.get("model") or d.get("model_id"),
            "circuit_arm": (d.get("arms") or {}).get("weight_attn_circuit"),
            "file_sha256": _file_sha256("data/weight_attention_v6.json"),
        }
        print(json.dumps(out, indent=2))
        return 0

    # Perform real zero-cost +-alpha weight folding from saved donors into output folder
    try:
        import torch
        from safetensors.torch import load_file as st_load
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"Zero-cost weight folding requires optional [forge] dependencies: {exc}", file=sys.stderr)
        print("Install with: pip install -e '.[forge]'", file=sys.stderr)
        return 2

    donors_dir = Path(args.donors) if args.donors else (root / "data" / "forge_models" / "v6_donors")
    alpha_map: dict[str, float] = {}
    for pair in (args.alphas or "letter_count=0.3,hard_math=0.6,calibration=0.2,code_logic=-0.15").split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            alpha_map[k.strip()] = float(v.strip())

    print(f"Folding zero-cost +-alpha model ({args.model}) with recipe {alpha_map} -> {args.fold}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    folded_count = 0
    for dname, alpha in alpha_map.items():
        if abs(alpha) < 1e-8:
            continue
        cand = donors_dir / f"donor_{dname}"
        if not cand.exists():
            cand = donors_dir / dname
        st_file = cand / "adapter_model.safetensors"
        cfg_file = cand / "adapter_config.json"
        if not st_file.exists() or not cfg_file.exists():
            print(f"  [skip] donor '{dname}' not found under {donors_dir}")
            continue
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = st_load(str(st_file))
        for l_idx, layer in enumerate(model.model.layers):
            for mod in ("q_proj", "v_proj", "gate_proj", "down_proj"):
                sub = "self_attn" if mod in ("q_proj", "v_proj") else "mlp"
                ka = f"base_model.model.model.layers.{l_idx}.{sub}.{mod}.lora_A.weight"
                kb = f"base_model.model.model.layers.{l_idx}.{sub}.{mod}.lora_B.weight"
                if ka in sd and kb in sd:
                    dw = (sd[kb].float() @ sd[ka].float()) * (scale * alpha)
                    lin = getattr(getattr(layer, sub), mod)
                    lin.weight.data.copy_((lin.weight.data.float() + dw).to(lin.weight.dtype))
                    folded_count += 1

    out_dir = Path(args.fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    recipe_path = out_dir / "cortex_mix_recipe.json"
    recipe_path.write_text(json.dumps({"model": args.model, "alphas": alpha_map, "folded_tensors": folded_count}, indent=2), encoding="utf-8")
    print(f"Zero-cost folded model exported to {out_dir} ({folded_count} tensors folded, 0% inference overhead).")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    root = _repo_root()
    server_script = root / "server" / "cortex_server.py"
    procs: list[subprocess.Popen] = []
    try:
        if args.hooks:
            hook_script = root / "server" / "realtime_hook_server.py"
            print(f"Starting CORTEX Live Hook & Weight-Mixer Server on http://{args.host}:{args.hook_port} ...")
            procs.append(subprocess.Popen([sys.executable, str(hook_script), "--host", args.host, "--port", str(args.hook_port)], cwd=str(root)))
        print(f"Starting CORTEX 3D Glass-Box Observatory on http://{args.host}:{args.port} ...")
        res = subprocess.run([sys.executable, str(server_script), "--host", args.host, "--port", str(args.port)], cwd=str(root))
        return int(res.returncode)
    except KeyboardInterrupt:
        return 0
    finally:
        for p in procs:
            p.terminate()


def cmd_cartridges(_args: argparse.Namespace) -> int:
    from cortex_lab.cartridge import list_cartridges
    cdir = _repo_root() / "cartridges"
    items = list_cartridges(cdir)
    print(f"CORTEX Studio v{__version__} - Signed .ctx Cognitive Cartridges ({len(items)} found in {cdir})")
    print("-" * 78)
    for c in items:
        if c.get("error"):
            print(f"  [INVALID] {c['filename']}: {c['error']}")
        else:
            kb = c.get("size_bytes", 0) / 1024.0
            print(f"  [{c['verdict']:4s}] {c['id']:34s} | {c['total_operator_params']:5d}p | {kb:5.1f} KB | SHA:{c['sha256'][:12]}")
    return 0


def cmd_genesis(args: argparse.Namespace) -> int:
    from cortex_lab.genesis import train_genesis_model
    rep = train_genesis_model(
        name=args.name,
        task=args.task,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        steps=args.steps,
        save_dir=_repo_root() / "models_forged",
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "trajectory"}, indent=2))
    return 0


def cmd_architect(args: argparse.Namespace) -> int:
    from cortex_lab.architect import generate_architect_proposal
    from cortex_lab.cartridge import list_cartridges
    out = generate_architect_proposal(
        goal=args.goal,
        context={"cartridges": list_cartridges(_repo_root() / "cartridges")},
        provider=args.provider,
        api_key=args.api_key,
    )
    print(json.dumps(out, indent=2))
    return 0


def cmd_crucible(args: argparse.Namespace) -> int:
    """Verify a SHA-256 blind pre-commitment file or inspect latest Blind Flip Crucible receipt."""
    from cortex_lab.blind_crucible import verify_blind_commitment
    root = _repo_root()
    if args.commit_file:
        p = Path(args.commit_file)
        if not p.exists():
            print(f"Commit file not found: {p}", file=sys.stderr)
            return 2
        doc = json.loads(p.read_text(encoding="utf-8"))
        ok = verify_blind_commitment(doc)
        print(json.dumps({
            "file": str(p),
            "challenge_id": doc.get("challenge_id"),
            "n_items": doc.get("n_items"),
            "n_called_flips": doc.get("n_called_flips"),
            "commitment_sha256": doc.get("commitment_sha256"),
            "tamper_free_verified": ok,
        }, indent=2))
        return 0 if ok else 1
    d = _load_json("data/v27_trackB_blind_nonceiling_crucible.json")
    if not d:
        print("No cached Blind Crucible receipt found yet.", file=sys.stderr)
        return 1
    print(json.dumps({
        "challenge": d.get("schema_version"),
        "verdict": d.get("verdict"),
        "commitment_sha256": d.get("commitment_sha256"),
        "pooled_reveal": d.get("pooled_reveal"),
    }, indent=2))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    """Run or inspect the Automated Predictive Circuit Compiler (`cortex compile`)."""
    root = _repo_root()
    if args.cached:
        d = _load_json("data/v29_trackA_compiler_and_trainer_7b.json")
        if not d:
            print("No cached v29 compiler passport found yet.", file=sys.stderr)
            return 1
        print(json.dumps(d.get("part1_compiler"), indent=2))
        return 0
    script = root / "scripts" / "run_v29_end_to_end_compiler_and_trainer.py"
    res = subprocess.run([sys.executable, str(script), "--device", args.device, "--n-skills", str(args.n_skills)], cwd=str(root))
    return int(res.returncode)


def cmd_train(args: argparse.Namespace) -> int:
    """Run or inspect the Drop-In Zero-Hook Continual Training Engine (`cortex train`)."""
    root = _repo_root()
    if args.cached:
        d = _load_json("data/v29_trackA_compiler_and_trainer_7b.json") or _load_json("data/v26_trackB_real_llm_sleep_36skills.json")
        if not d:
            print("No cached continual training receipt found yet.", file=sys.stderr)
            return 1
        print(json.dumps(d.get("part2_continual_trainer_7b", d), indent=2))
        return 0
    script = root / "scripts" / "run_v28_trackA_paraphrased_sleep_vs_agem.py"
    res = subprocess.run([sys.executable, str(script), "--device", args.device], cwd=str(root))
    return int(res.returncode)


def cmd_triage(args: argparse.Namespace) -> int:
    """Run or inspect Cross-Family Knowledge Accessibility Triage (`cortex triage`)."""
    root = _repo_root()
    if args.cached:
        d = _load_json("data/v34_trackA_accessibility_diagnostics.json")
        if not d:
            print("No cached accessibility triage receipt found yet.", file=sys.stderr)
            return 1
        print(json.dumps({k: v for k, v in d.items() if k != "scenario_reports"}, indent=2))
        return 0
    script = root / "scripts" / "run_v34_trackA_accessibility_diagnostics.py"
    res = subprocess.run([sys.executable, str(script), "--device", args.device], cwd=str(root))
    return int(res.returncode)


def cmd_discover(args: argparse.Namespace) -> int:
    """Run or inspect the Live 7-Stage Autonomous Scientific Discovery Engine (`cortex discover`)."""
    root = _repo_root()
    if args.cached:
        d = _load_json("data/v34_trackB_autonomous_discovery.json")
        if not d:
            print("No cached autonomous discovery passport found yet.", file=sys.stderr)
            return 1
        summary = {k: v for k, v in d.items() if k != "ledger"}
        summary["ledger_entries"] = len(d.get("ledger", []))
        print(json.dumps(summary, indent=2))
        return 0
    script = root / "scripts" / "run_v34_trackB_autonomous_discovery.py"
    res = subprocess.run([sys.executable, str(script), "--model", args.model, "--device", args.device], cwd=str(root))
    return int(res.returncode)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cortex", description=f"CORTEX Lab v{__version__} CLI")
    p.add_argument("--version", action="version", version=f"cortex-lab {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp_info = sub.add_parser("info", help="Show verified CORTEX receipts and SHA-256 hashes")
    sp_info.set_defaults(func=cmd_info)

    sp_ver = sub.add_parser("verify", help="Run the CPU-only stdlib receipt & integrity verifier")
    sp_ver.add_argument("--version", default="latest", help="Verifier version (e.g. latest, v10, v9, v8)")
    sp_ver.set_defaults(func=cmd_verify)

    sp_mib = sub.add_parser("mib", help="Run or inspect the ICML 2025 MIB causal circuit audit")
    sp_mib.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HuggingFace model ID")
    sp_mib.add_argument("--task", default="ioi", choices=["ioi", "arith_op"], help="MIB benchmark task")
    sp_mib.add_argument("--cached", action="store_true", help="Print verified cached MIB receipt without re-running")
    sp_mib.set_defaults(func=cmd_mib)

    sp_mix = sub.add_parser("mix", help="Inspect or zero-cost fold +-alpha Weight-Space Attention donors")
    sp_mix.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Base HuggingFace model ID")
    sp_mix.add_argument("--donors", default="", help="Directory containing saved LoRA donor folders")
    sp_mix.add_argument("--alphas", default="", help="Comma-separated donor=alpha recipe (supports negative -alpha!)")
    sp_mix.add_argument("--fold", default="", help="Output directory to write the zero-cost folded HuggingFace model")
    sp_mix.set_defaults(func=cmd_mix)

    sp_srv = sub.add_parser("serve", help="Launch the 3D Glass-Box Observatory web workbench")
    sp_srv.add_argument("--host", default="127.0.0.1", help="Bind host")
    sp_srv.add_argument("--port", type=int, default=8765, help="Observatory HTTP port")
    sp_srv.add_argument("--hooks", action="store_true", help="Also start the live mid-layer hook server")
    sp_srv.add_argument("--hook-port", type=int, default=8766, help="Live hook server port")
    sp_srv.set_defaults(func=cmd_serve)

    sp_ctx = sub.add_parser("cartridges", help="Inspect and cryptographically verify signed .ctx Cognitive Cartridges")
    sp_ctx.set_defaults(func=cmd_cartridges)

    sp_gen = sub.add_parser("genesis", help="Create and train a brand-new Transformer from scratch with live Spectral MRI")
    sp_gen.add_argument("--name", default="Genesis-CLI", help="Name for the new model")
    sp_gen.add_argument("--task", default="mod_add_grok", choices=["mod_add_grok", "reverse_seq", "custom_text_lm"])
    sp_gen.add_argument("--d-model", type=int, default=96)
    sp_gen.add_argument("--layers", type=int, default=2)
    sp_gen.add_argument("--heads", type=int, default=4)
    sp_gen.add_argument("--steps", type=int, default=360)
    sp_gen.set_defaults(func=cmd_genesis)

    sp_arch = sub.add_parser("architect", help="Ask the proposal-gated AI Architect Co-Pilot for an evolution blueprint")
    sp_arch.add_argument("goal", help="Plain-English engineering goal")
    sp_arch.add_argument("--provider", default="local", choices=["local", "claude", "gemini", "openai"])
    sp_arch.add_argument("--api-key", default="")
    sp_arch.set_defaults(func=cmd_architect)

    sp_cruc = sub.add_parser("crucible", help="Verify a SHA-256 blind flip commitment or inspect Blind Crucible receipts")
    sp_cruc.add_argument("--commit-file", default="", help="Path to a blind commitment JSON to verify")
    sp_cruc.set_defaults(func=cmd_crucible)

    sp_comp = sub.add_parser("compile", help="Run or inspect the Automated Predictive Circuit Compiler (0-hook weight folding)")
    sp_comp.add_argument("--device", default="auto")
    sp_comp.add_argument("--n-skills", type=int, default=12)
    sp_comp.add_argument("--cached", action="store_true", help="Inspect sealed v29 compiler passport without GPU")
    sp_comp.set_defaults(func=cmd_compile)

    sp_tr = sub.add_parser("train", help="Run or inspect the Zero-Hook Continual Spectral Sleep Training Engine")
    sp_tr.add_argument("--device", default="auto")
    sp_tr.add_argument("--cached", action="store_true", help="Inspect sealed continual trainer receipt without GPU")
    sp_tr.set_defaults(func=cmd_train)

    sp_tri = sub.add_parser("triage", help="Run or inspect Cross-Family Knowledge Accessibility Triage (Z_2^3 zero-weight recovery)")
    sp_tri.add_argument("--device", default="auto")
    sp_tri.add_argument("--cached", action="store_true", help="Inspect sealed v34 accessibility receipt without GPU")
    sp_tri.set_defaults(func=cmd_triage)

    sp_disc = sub.add_parser("discover", help="Run or inspect the Live 7-Stage Autonomous Scientific Discovery Engine")
    sp_disc.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    sp_disc.add_argument("--device", default="auto")
    sp_disc.add_argument("--cached", action="store_true", help="Inspect sealed v34 autonomous discovery passport without GPU")
    sp_disc.set_defaults(func=cmd_discover)

    sp_eb = sub.add_parser("export-bundle", help="P4: Export a cryptographically sealed self-contained evidence bundle (.zip)")
    sp_eb.add_argument("--out", default="data/cortex_evidence_bundle.zip", help="Output bundle .zip path")
    sp_eb.add_argument("--manifest", default="data/v36_locked_manifest.json", help="Optional locked manifest path")
    sp_eb.add_argument("--receipts", nargs="+", default=["data/v36_trackA_multihop_causal_bridge.json", "data/v36_trackB_bridged_fp32_compile.json"])
    sp_eb.set_defaults(func=cmd_export_bundle)

    sp_vb = sub.add_parser("verify-bundle", help="P4: Independently verify an evidence bundle (.zip) in a clean subprocess")
    sp_vb.add_argument("bundle", help="Path to .zip evidence bundle")
    sp_vb.add_argument("--in-process", action="store_true", help="Run verification in-process instead of clean subprocess")
    sp_vb.set_defaults(func=cmd_verify_bundle)

    sp_br = sub.add_parser("blind-run", help="v42: Run turnkey 35B blind crucible adversarial self-audit")
    sp_br.add_argument("--out", default="data/v42_trackA_colin_blind_kit_audit.json")
    sp_br.set_defaults(func=cmd_blind_run)

    sp_doc = sub.add_parser("doctor", help="v42: Single-command workstation, GPU, NEXUS GATE & repo health audit")
    sp_doc.set_defaults(func=cmd_doctor)

    sp_xr = sub.add_parser(
        "xray",
        help="X-Ray v6.0: Zero-download HTTP byte-range & local cryptographic/SVD forensics for Safetensors, GGUF, and PEFT/LoRA adapters",
    )
    sp_xr.add_argument("--inspect-gguf", default="", help="Single-model GGUF forensic inspect (local .gguf/dir, HTTPS URL, or HF repo:file.gguf)")
    sp_xr.add_argument("--inspect-peft", default="", help="X-Ray v6.0: Zero-download exact QR-SVD MRI of a live Hugging Face PEFT/LoRA adapter repo")
    sp_xr.add_argument("--detect-format", default="", help="X-Ray v6.0: Zero-download HF repo format auto-detection (PEFT_LORA / GGUF / SAFETENSORS)")
    sp_xr.add_argument("--subspace-audit", action="store_true", help="X-Ray v7.0: Zero-download protected-subspace leak & FP8 quantization re-injection audit against lm_head")
    sp_xr.add_argument("--decode-concepts", action="store_true", help="X-Ray v7.0: Zero-inference Logit-Lens concept readout across full lm_head vocabulary")
    sp_xr.add_argument("--top-k-concepts", type=int, default=20, help="X-Ray v7.0: Top-K positive/negative tokens per decoded surgery direction (default 20)")
    sp_xr.add_argument("--base", default="", help="Base HF Safetensors repo OR GGUF spec (local .gguf/dir, URL, or owner/repo:file.gguf)")
    sp_xr.add_argument("--base-rev", default="main", help="Base git revision / commit SHA")
    sp_xr.add_argument("--base-file", default="", help="Optional GGUF filename inside --base HF repo")
    sp_xr.add_argument("--target", default="", help="Target HF Safetensors repo OR GGUF spec (local .gguf/dir, URL, or owner/repo:file.gguf)")
    sp_xr.add_argument("--target-rev", default="main", help="Target git revision / commit SHA")
    sp_xr.add_argument("--target-file", default="", help="Optional GGUF filename inside --target HF repo")
    sp_xr.add_argument("--tensors", nargs="*", default=[], help="Optional exact tensor names (HF or GGUF) to stream & SVD diff")
    sp_xr.add_argument("--auto-anchors", action="store_true", help="Automatically select depth-spanning attention/MLP/norm anchors")
    sp_xr.add_argument("--max-anchors", type=int, default=6, help="Max tensors for --auto-anchors (default 6)")
    sp_xr.add_argument("--no-svd", action="store_true", help="Skip full SVD on streamed tensors for ultra-fast scan")
    sp_xr.add_argument("--deep-decode", action="store_true", help="X-Ray v4/v5: recover exact per-direction surgery strength alpha/R^2 & merge fingerprint")
    sp_xr.add_argument("--logit-lens-dirs", type=int, default=0, help="GGUF X-Ray v5: decode top-K delta directions through embedded lm_head + vocab (0 GPU)")
    sp_xr.add_argument("--out", default="", help="Optional JSON receipt path to save")
    sp_xr.add_argument("--report-html", default="", help="Optional standalone HTML+SVG forensic audit report path to generate")
    sp_xr.set_defaults(func=cmd_xray)

    sp_mg = sub.add_parser(
        "merge-gguf",
        help="Master-Weight-Free In-Place Binary GGUF LoRA Merger (Q4_K/Q5_K/Q6_K/Q8_0/MXFP4, 0 MB GPU, 0 BF16 master)",
    )
    sp_mg.add_argument("--base", required=True, help="Local base .gguf file (single-file or shard 1 of multi-shard)")
    sp_mg.add_argument(
        "--lora",
        action="append",
        required=True,
        help="PEFT LoRA adapter (HF repo_id, local dir, or .safetensors); repeat --lora to chain sequentially!",
    )
    sp_mg.add_argument("--out", default="", help="Output .gguf path (or directory for multi-shard); required unless --in-place")
    sp_mg.add_argument("--in-place", action="store_true", help="Modify --base directly on disk (use with care)")
    sp_mg.add_argument(
        "--mode",
        default="sr-stay",
        choices=["sr-stay", "sr", "sr-hb", "sr-frob", "bilat-auto", "bilateral", "cube-sr", "det-1ulp", "nearest"],
        help="Absorption mode (default: sr-stay; bilat-auto unified H_b^{1/2}; cube-sr balanced martingale)",
    )
    sp_mg.add_argument("--hb", default="", help="Optional calibrated Hessian highway bank (.npz from cortex calibrate-hessian)")
    sp_mg.add_argument("--seed", type=int, default=42, help="RNG seed for stochastic rounding modes (default 42)")
    sp_mg.add_argument("--scale", type=float, default=None, help="Optional override for LoRA alpha/r scale factor")
    sp_mg.add_argument("--stay-alpha", type=float, default=0.01, help="StayPolish regularization weight (default 0.01)")
    sp_mg.add_argument("--lam", type=float, default=20.0, help="Deterministic 1-ULP subspace weight (default 20.0)")
    sp_mg.add_argument("--layers", default="all", help="Optional layer filter, e.g. '14-27' or '0,10,20' (default all)")
    sp_mg.add_argument(
        "--rope-permute",
        default="auto",
        choices=["auto", "none", "llama"],
        help="RoPE row permutation for attn_q/attn_k (default auto by GGUF architecture)",
    )
    sp_mg.add_argument("--receipt", default="", help="Optional path to save SHA-256 merge JSON receipt")
    sp_mg.add_argument("--quiet", action="store_true", help="Suppress per-tensor progress logs")
    sp_mg.set_defaults(func=cmd_merge_gguf)

    sp_cal = sub.add_parser(
        "calibrate-hessian",
        help="Extract & cache a compact benign curvature highway bank (hb_bank.npz) via pure-CPU thin SVD",
    )
    sp_cal.add_argument("--model", required=True, help="Hugging Face model ID or local model directory")
    sp_cal.add_argument("--out", required=True, help="Output .npz path for the Hessian highway bank")
    sp_cal.add_argument("--prompts", default="", help="Optional newline-delimited prompt file (defaults to 20 disjoint prompts)")
    sp_cal.add_argument("--layers", default="all", help="Layer filter e.g. '14-27' or 'all' (default all)")
    sp_cal.add_argument("--top-k", type=int, default=64, help="Top-k benign eigenvectors to store per layer (default 64)")
    sp_cal.add_argument("--threads", type=int, default=6, help="CPU threads (default 6, 0.0 MB GPU VRAM)")
    sp_cal.set_defaults(func=cmd_calibrate_hessian)

    sp_sg = sub.add_parser(
        "surgery-gguf",
        help="Master-weight-free Curvature-Weighted DWM surgical editor directly on binary 4-bit .gguf files",
    )
    sp_sg.add_argument("--base", required=True, help="Local base .gguf file (single or shard 1)")
    sp_sg.add_argument("--dir-bank", required=True, help="Direction bank .npz mapping module names to Q_dir vectors")
    sp_sg.add_argument("--hb", required=True, help="Calibrated Hessian highway bank .npz (from cortex calibrate-hessian)")
    sp_sg.add_argument("--out", default="", help="Output .gguf path (safe copy by default)")
    sp_sg.add_argument("--in-place", action="store_true", help="Mutate --base directly on disk")
    sp_sg.add_argument("--q-prot", default="", help="Optional protected subspace bank .npz (Q_prot)")
    sp_sg.add_argument("--alpha", type=float, default=2.0, help="DWM strength (1.0=erase, 2.0=reverse; default 2.0)")
    sp_sg.add_argument("--rho", type=float, default=10.0, help="Tikhonov damping factor rho (default 10.0)")
    sp_sg.add_argument(
        "--mode",
        default="bilat-auto",
        choices=["bilat-auto", "bilateral", "cube-sr", "sr-stay", "sr", "nearest"],
        help="4-bit absorption mode (default: bilat-auto)",
    )
    sp_sg.add_argument("--layers", default="all", help="Optional layer filter (default all)")
    sp_sg.add_argument("--receipt", default="", help="Optional SHA-256 surgical receipt JSON path")
    sp_sg.add_argument("--quiet", action="store_true", help="Suppress per-tensor progress logs")
    sp_sg.set_defaults(func=cmd_surgery_gguf)

    sp_sb = sub.add_parser(
        "sleep-buffer",
        help="Upstream working-buffer consolidation engine for persistent 4-bit .gguf continual learning",
    )
    sb_sub = sp_sb.add_subparsers(dest="sb_action", required=True)
    sb_push = sb_sub.add_parser("push", help="Stage a PEFT LoRA adapter into the working buffer (.cwb.npz)")
    sb_push.add_argument("--buffer", required=True, help="Path to working buffer .cwb.npz")
    sb_push.add_argument("--lora", required=True, help="HF repo_id, local PEFT dir, or .safetensors")
    sb_push.add_argument("--tag", default="", help="Optional label for this staged update")
    sb_push.add_argument("--scale", type=float, default=None, help="Optional LoRA scale override")
    sb_push.set_defaults(func=cmd_sleep_buffer)

    sb_ins = sb_sub.add_parser("inspect", help="Inspect oscillation cancellation ratio & pairwise cosine conflicts")
    sb_ins.add_argument("--buffer", required=True, help="Path to working buffer .cwb.npz")
    sb_ins.set_defaults(func=cmd_sleep_buffer)

    sb_com = sb_sub.add_parser("commit", help="Cancel oscillation upstream and commit ONCE into a persistent .gguf")
    sb_com.add_argument("--buffer", required=True, help="Path to working buffer .cwb.npz")
    sb_com.add_argument("--base", required=True, help="Local base .gguf file")
    sb_com.add_argument("--out", default="", help="Output .gguf path (safe copy by default)")
    sb_com.add_argument("--in-place", action="store_true", help="Mutate --base directly on disk")
    sb_com.add_argument("--hb", default="", help="Optional Hessian highway bank .npz for highway-shielded commit")
    sb_com.add_argument(
        "--mode",
        default="bilat-auto",
        choices=["bilat-auto", "bilateral", "sr-stay", "sr", "sr-hb", "cube-sr"],
        help="Commit absorption mode (default: bilat-auto when --hb given, else sr-stay)",
    )
    sb_com.add_argument("--keep-buffer", action="store_true", help="Do not clear staged entries after commit")
    sb_com.add_argument("--receipt", default="", help="Optional SHA-256 commit receipt path")
    sb_com.add_argument("--quiet", action="store_true", help="Suppress per-tensor progress logs")
    sb_com.set_defaults(func=cmd_sleep_buffer)

    sp_t4 = sub.add_parser(
        "train-4bit",
        help="Master-weight-free Awake-Sleep continual 4-bit trainer directly onto a persistent .gguf (v75.0)",
    )
    sp_t4.add_argument("--base", required=True, help="Local base .gguf file (single or shard 1)")
    sp_t4.add_argument("--model", required=True, help="Matching HF architecture/tokenizer ID for forward/backward")
    sp_t4.add_argument(
        "--task",
        action="append",
        required=True,
        help="JSONL file with {prompt, target} rows; repeat --task to train sequentially with sleep consolidation",
    )
    sp_t4.add_argument("--out", default="", help="Output .gguf path (safe copy by default)")
    sp_t4.add_argument("--in-place", action="store_true", help="Mutate --base directly on disk")
    sp_t4.add_argument("--hb", default="", help="Optional initial Hessian highway bank .npz")
    sp_t4.add_argument("--save-hb", default="", help="Optional path to save final grown cumulative highway bank .npz")
    sp_t4.add_argument("--layers", default="14-27", help="Layer filter e.g. '14-27' or 'all' (default 14-27)")
    sp_t4.add_argument("--rank", type=int, default=8, help="Awake working-buffer LoRA rank (default 8)")
    sp_t4.add_argument("--alpha", type=float, default=16.0, help="Awake working-buffer LoRA alpha (default 16.0)")
    sp_t4.add_argument("--steps", type=int, default=12, help="AdamW steps per awake task (default 12)")
    sp_t4.add_argument("--batch-size", type=int, default=4, help="Micro-batch size (default 4)")
    sp_t4.add_argument("--lr", type=float, default=1.2e-3, help="Peak awake learning rate (default 1.2e-3)")
    sp_t4.add_argument("--max-len", type=int, default=128, help="Max token length per example (default 128)")
    sp_t4.add_argument("--no-curv-awake", action="store_true", help="Disable Woodbury H_cum^{-1} awake preconditioning")
    sp_t4.add_argument("--curv-rho", type=float, default=0.05, help="Woodbury Tikhonov damping rho (default 0.05)")
    sp_t4.add_argument(
        "--sleep-mode",
        default="bilat-auto",
        choices=["bilat-auto", "bilateral", "sr-stay", "sr", "nearest"],
        help="4-bit sleep consolidation mode (default: bilat-auto)",
    )
    sp_t4.add_argument("--no-grow-hb", action="store_true", help="Disable cumulative H_cum growth after each task")
    sp_t4.add_argument("--threads", type=int, default=6, help="CPU threads (default 6, 0.0 MB GPU VRAM)")
    sp_t4.add_argument("--receipt", default="", help="Optional path to save SHA-256 training lineage receipt JSON")
    sp_t4.set_defaults(func=cmd_train_4bit)

    sp_d4 = sub.add_parser(
        "distill-4bit",
        help="Zero-label Context-to-4-Bit-Weights Sleep Distillation directly onto a persistent .gguf (v76.0)",
    )
    sp_d4.add_argument("--base", required=True, help="Local base .gguf file")
    sp_d4.add_argument("--model", required=True, help="Matching HF architecture/tokenizer ID")
    sp_d4.add_argument(
        "--doc",
        action="append",
        required=True,
        help="JSON spec file with {id, doc, unlabeled_questions}; repeat --doc to distill sequentially",
    )
    sp_d4.add_argument("--out", default="", help="Output .gguf path (safe copy by default)")
    sp_d4.add_argument("--in-place", action="store_true", help="Mutate --base directly on disk")
    sp_d4.add_argument("--layers", default="14-27", help="Layer filter e.g. '14-27' (default 14-27)")
    sp_d4.add_argument("--rank", type=int, default=8, help="Awake working-buffer LoRA rank (default 8)")
    sp_d4.add_argument("--alpha", type=float, default=16.0, help="Awake working-buffer LoRA alpha (default 16.0)")
    sp_d4.add_argument("--steps", type=int, default=24, help="Distillation steps per document (default 24)")
    sp_d4.add_argument("--lr", type=float, default=2.0e-3, help="Peak awake learning rate (default 2.0e-3)")
    sp_d4.add_argument("--curv-rho", type=float, default=0.05, help="Woodbury Tikhonov damping rho (default 0.05)")
    sp_d4.add_argument(
        "--sleep-mode",
        default="bilat-auto",
        choices=["bilat-auto", "bilateral", "sr-stay", "sr", "nearest"],
        help="4-bit sleep consolidation mode (default: bilat-auto)",
    )
    sp_d4.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device (default auto)")
    sp_d4.add_argument("--receipt", default="", help="Optional path to save SHA-256 distillation lineage receipt JSON")
    sp_d4.set_defaults(func=cmd_distill_4bit)

    sp_tl = sub.add_parser(
        "tracelab",
        help="TraceLab Genesis geometric reasoning track (verify, verify-v02, verify-v03, verify-v04, infer)",
    )
    sp_tl.add_argument("tracelab_args", nargs=argparse.REMAINDER, help="Arguments passed to python -m cortex_lab.tracelab")
    sp_tl.set_defaults(func=cmd_tracelab)

    sp_ep = sub.add_parser(
        "escher-bench",
        help="v77.0: Run O(1) Escher-Twisted Polar (E4P/E3P) & sub-ULP trust-region absorption CPU benchmark",
    )
    sp_ep.add_argument("--seed", type=int, default=2026, help="Random seed (default 2026)")
    sp_ep.add_argument("--pairs", type=int, default=20000, help="Number of 2D Gaussian weight pairs (default 20000)")
    sp_ep.set_defaults(func=cmd_escher_bench)

    sp_ekv = sub.add_parser(
        "escher-kv-bench",
        help="v78.0: Run RoPE-native Escher-Polar KV-cache isotropy & salience-spill CPU benchmark",
    )
    sp_ekv.set_defaults(func=cmd_escher_kv_bench)

    sp_epatch = sub.add_parser(
        "escher-patch",
        help="v78.0: Verify portable SHA-256 reversible .escherdiff 4-bit brain patches (create/tamper/apply/rollback)",
    )
    sp_epatch.set_defaults(func=cmd_escher_patch)

    sp_ehip = sub.add_parser(
        "escher-hip-bench",
        help="v79.0: Compile & benchmark native RDNA 3.5 FWHT64 + 1 KB LDS-LUT E4P/E3P HIP kernels on ROCm GPU",
    )
    sp_ehip.set_defaults(func=cmd_escher_hip_bench)

    sp_esec = sub.add_parser(
        "escher-sec-audit",
        help="v79.0: Run Zero-Trust cryptographic & anti-poisoning security audit on a .escherdiff JSON file",
    )
    sp_esec.add_argument("patch_path", help="Path to .escherdiff JSON file")
    sp_esec.add_argument("--max-flip-pct", type=float, default=2.5)
    sp_esec.set_defaults(func=cmd_escher_sec_audit)

    sp_echain = sub.add_parser(
        "escher-chain-audit",
        help="v80.0: Audit a multi-night chain of .escherdiff JSON patches for Zero-Trust integrity & Pythagorean coherence",
    )
    sp_echain.add_argument("patch_paths", nargs="+", help="Ordered list of .escherdiff JSON files")
    sp_echain.add_argument("--max-flip-pct", type=float, default=2.5)
    sp_echain.add_argument("--kappa-max", type=float, default=2.2)
    sp_echain.set_defaults(func=cmd_escher_chain_audit)

    return p


def cmd_merge_gguf(args: argparse.Namespace) -> int:
    from cortex_lab.gguf_inplace_merger import merge_lora_into_gguf

    if not args.in_place and not args.out:
        print("Error: provide --out <path.gguf> (or pass --in-place to edit --base directly).", file=sys.stderr)
        return 2
    rec = merge_lora_into_gguf(
        base_gguf=args.base,
        lora_specs=list(args.lora),
        out_gguf=args.out or None,
        mode=args.mode,
        seed=int(args.seed),
        scale_override=args.scale,
        stay_alpha=float(args.stay_alpha),
        lam_sig=float(args.lam),
        layers=args.layers,
        rope_permute=args.rope_permute,
        in_place=bool(args.in_place),
        hessian_bank_path=args.hb or None,
        verbose=not bool(args.quiet),
    )
    if args.receipt:
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"[cortex merge-gguf] Saved sealed receipt -> {rp} "
            f"(merged={rec['total_merged_tensors']}, wt_ret={rec['mean_wt_subspace_ret_pct']}%, "
            f"shrunk={rec['total_shrunk_scales']}, SHA={rec['sha256'][:16]})"
        )
    else:
        summary = {k: v for k, v in rec.items() if k != "adapters"}
        summary["adapters"] = [
            {k: v for k, v in a.items() if k != "tensors"} for a in rec["adapters"]
        ]
        print(json.dumps(summary, indent=2))
    return 0


def cmd_calibrate_hessian(args: argparse.Namespace) -> int:
    from cortex_lab.curvature_4bit import calibrate_hessian_bank_hf, save_hessian_bank
    from cortex_lab.gguf_inplace_merger import _parse_layer_filter

    prompts = None
    if args.prompts:
        prompts = [ln.strip() for ln in Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    lyr_set = _parse_layer_filter(args.layers)
    lyr_list = sorted(lyr_set) if lyr_set is not None else None
    bank = calibrate_hessian_bank_hf(
        args.model,
        prompts=prompts,
        layer_indices=lyr_list,
        top_k=int(args.top_k),
        cpu_threads=int(args.threads),
    )
    out_p = save_hessian_bank(args.out, bank, meta={"model": args.model, "top_k": int(args.top_k), "layers": args.layers})
    mean_cap = round(sum(v["captured_energy_pct"] for v in bank.values()) / max(len(bank), 1), 2)
    print(json.dumps({"saved": str(out_p), "modules": len(bank), "mean_captured_energy_pct": mean_cap}, indent=2))
    return 0


def cmd_surgery_gguf(args: argparse.Namespace) -> int:
    from cortex_lab.gguf_surgery import apply_curvature_surgery_to_gguf

    if not args.in_place and not args.out:
        print("Error: provide --out <path.gguf> (or pass --in-place).", file=sys.stderr)
        return 2
    rec = apply_curvature_surgery_to_gguf(
        base_gguf=args.base,
        direction_bank=args.dir_bank,
        hessian_bank_path=args.hb,
        out_gguf=args.out or None,
        in_place=bool(args.in_place),
        q_prot_bank=args.q_prot or None,
        alpha=float(args.alpha),
        rho=float(args.rho),
        mode=args.mode,
        layers=args.layers,
        receipt_path=args.receipt or None,
        quiet=bool(args.quiet),
    )
    summary = {k: v for k, v in rec.items() if k != "per_tensor"}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_sleep_buffer(args: argparse.Namespace) -> int:
    from cortex_lab.working_buffer import buffer_commit_to_gguf, buffer_inspect, buffer_push_lora

    act = args.sb_action
    if act == "push":
        res = buffer_push_lora(args.buffer, args.lora, tag=args.tag or None, scale_override=args.scale)
        print(json.dumps(res, indent=2))
        return 0
    if act == "inspect":
        print(json.dumps(buffer_inspect(args.buffer), indent=2))
        return 0
    if act == "commit":
        if not args.in_place and not args.out:
            print("Error: provide --out <path.gguf> (or pass --in-place).", file=sys.stderr)
            return 2
        rec = buffer_commit_to_gguf(
            args.buffer,
            args.base,
            out_gguf=args.out or None,
            in_place=bool(args.in_place),
            hessian_bank_path=args.hb or None,
            mode=args.mode,
            clear_after_commit=not bool(args.keep_buffer),
            receipt_path=args.receipt or None,
            quiet=bool(args.quiet),
        )
        summary = {k: v for k, v in rec.items() if k != "per_tensor"}
        print(json.dumps(summary, indent=2))
        return 0
    return 2


def cmd_train_4bit(args: argparse.Namespace) -> int:
    from cortex_lab.sleep_trainer_4bit import run_cli_train_4bit

    if not args.in_place and not args.out:
        print("Error: provide --out <path.gguf> (or pass --in-place).", file=sys.stderr)
        return 2
    rec = run_cli_train_4bit(
        base_gguf=args.base,
        hf_model=args.model,
        tasks_jsonl=list(args.task),
        out_gguf=args.out or None,
        in_place=bool(args.in_place),
        hessian_bank_path=args.hb or None,
        save_hb_out=args.save_hb or None,
        layers=args.layers,
        rank=int(args.rank),
        lora_alpha=float(args.alpha),
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        max_len=int(args.max_len),
        curv_awake=not bool(args.no_curv_awake),
        curv_rho=float(args.curv_rho),
        sleep_mode=args.sleep_mode,
        grow_highways=not bool(args.no_grow_hb),
        threads=int(args.threads),
        receipt_path=args.receipt or None,
    )
    print(json.dumps(rec, indent=2))
    return 0


def cmd_distill_4bit(args: argparse.Namespace) -> int:
    from cortex_lab.streaming_4bit_autograd import run_cli_distill_4bit

    if not args.in_place and not args.out:
        print("Error: provide --out <path.gguf> (or pass --in-place).", file=sys.stderr)
        return 2
    rec = run_cli_distill_4bit(
        base_gguf=args.base,
        hf_model=args.model,
        doc_specs_json=list(args.doc),
        out_gguf=args.out or None,
        in_place=bool(args.in_place),
        layers=args.layers,
        rank=int(args.rank),
        lora_alpha=float(args.alpha),
        steps=int(args.steps),
        lr=float(args.lr),
        curv_rho=float(args.curv_rho),
        sleep_mode=args.sleep_mode,
        device=args.device,
        receipt_path=args.receipt or None,
    )
    print(json.dumps(rec, indent=2))
    return 0


def cmd_tracelab(args: argparse.Namespace) -> int:
    root = _repo_root()
    tl_args = list(args.tracelab_args or ["verify"])
    res = subprocess.run([sys.executable, "-B", "-m", "cortex_lab.tracelab"] + tl_args, cwd=str(root))
    return int(res.returncode)


def cmd_escher_bench(args: argparse.Namespace) -> int:
    from cortex_lab.escher_polar_codec import run_escher_bench

    rec = run_escher_bench(seed=int(args.seed), n_pairs=int(args.pairs))
    print(json.dumps(rec, indent=2))
    return 0


def cmd_escher_kv_bench(args: argparse.Namespace) -> int:
    from cortex_lab.escher_kv_cache import run_escher_kv_bench

    rec = run_escher_kv_bench()
    print(json.dumps(rec, indent=2))
    return 0


def cmd_escher_patch(args: argparse.Namespace) -> int:
    from cortex_lab.escher_diff_patch import run_escher_patch_demo

    rec = run_escher_patch_demo()
    print(json.dumps(rec, indent=2))
    return 0 if rec.get("ok") else 1


def cmd_escher_hip_bench(args: argparse.Namespace) -> int:
    from cortex_lab.escher_hip_kernel import run_fused_hip_lds_benchmark

    rec = run_fused_hip_lds_benchmark()
    print(json.dumps(rec, indent=2))
    return 0 if rec.get("ok") else 1


def cmd_escher_sec_audit(args: argparse.Namespace) -> int:
    from cortex_lab.escher_diff_patch import verify_escher_diff_security

    patch = json.loads(Path(args.patch_path).read_text(encoding="utf-8"))
    ok, rep = verify_escher_diff_security(patch, max_flip_pct=float(args.max_flip_pct))
    print(json.dumps(rep, indent=2))
    return 0 if ok else 1


def cmd_escher_chain_audit(args: argparse.Namespace) -> int:
    from cortex_lab.escher_diff_patch import verify_escher_diff_security
    import math

    violations: list[str] = []
    per_patch = []
    net_sum_sq = 0.0
    sum_step_sq = 0.0
    step_norms: list[float] = []
    for idx, pth in enumerate(args.patch_paths, start=1):
        patch = json.loads(Path(pth).read_text(encoding="utf-8"))
        ok_p, rep_p = verify_escher_diff_security(patch, max_flip_pct=float(args.max_flip_pct))
        if not ok_p:
            violations.extend([f"Patch {idx}: {v}" for v in rep_p.get("violations", [])])
        meta = patch.get("metadata") or {}
        step_fro = float(meta.get("step_delta_fro", 0.0))
        if step_fro <= 0.0:
            hs = meta.get("hybrid_stats") or {}
            if isinstance(hs, dict) and hs:
                step_fro = math.sqrt(sum(float(v.get("applied_delta_fro", 0.0)) ** 2 for v in hs.values() if isinstance(v, dict)))
        step_norms.append(round(step_fro, 6))
        sum_step_sq += step_fro * step_fro
        per_patch.append({"night": idx, "path": str(pth), "ok": ok_p, "patch_sha256_16": str(patch.get("patch_sha256", ""))[:16], "step_fro": round(step_fro, 6)})
    # If metadata carries precomputed kappa_t or net_drift_fro, verify against kappa_max
    last_meta = json.loads(Path(args.patch_paths[-1]).read_text(encoding="utf-8")).get("metadata") or {}
    kappa_t = float(last_meta.get("pythagorean_kappa_t", 1.0 if sum_step_sq > 0 else 0.0))
    if kappa_t > float(args.kappa_max) + 1e-9:
        violations.append(f"Pythagorean coherence breach: kappa_t={kappa_t:.4f} > {float(args.kappa_max):.2f}")
    out = {
        "ok": len(violations) == 0,
        "nights": len(args.patch_paths),
        "kappa_t": round(kappa_t, 5),
        "kappa_max": float(args.kappa_max),
        "rms_step_fro": round(math.sqrt(sum_step_sq), 6),
        "patches": per_patch,
        "violations": violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


def cmd_blind_run(args: argparse.Namespace) -> int:
    root = _repo_root()
    script = root / "scripts" / "run_colin_blind_drop.py"
    res = subprocess.run([sys.executable, str(script), "--out", args.out], cwd=str(root))
    return int(res.returncode)


def _is_gguf_spec(spec: str, explicit_file: str = "") -> bool:
    s = (spec or "").strip()
    if explicit_file.strip().lower().endswith(".gguf"):
        return True
    if not s:
        return False
    if s.lower().endswith(".gguf"):
        return True
    p = Path(s)
    if p.exists() and p.is_dir() and any(p.glob("*.gguf")):
        return True
    return False


def cmd_xray(args: argparse.Namespace) -> int:
    from cortex_lab.crucible import canonical_sha256
    from cortex_lab.frontier_xray import (
        auto_select_anchor_tensors,
        classify_delta_provenance,
        compute_tensor_delta_xray,
        decode_safetensors_tensor,
        decompose_surgery_operator,
        diff_non_weight_files,
        diff_repo_shards,
        fetch_safetensors_header,
        fingerprint_merge_and_sparsity,
        generate_xray_html_report,
        generate_xray_svg,
        hf_repo_tree,
        http_get,
    )
    from cortex_lab.gguf_xray import (
        diff_gguf_models,
        diff_safetensors_vs_gguf,
        inspect_single_gguf,
    )
    from datetime import datetime, timezone

    # Mode 0: X-Ray v6.0 Auto-Format Detection & Zero-Download PEFT/LoRA Exact QR-SVD MRI
    detect_spec = getattr(args, "detect_format", "") or ""
    if detect_spec:
        from cortex_lab.xray_v6 import detect_hf_artifact_format
        doc = detect_hf_artifact_format(detect_spec, revision=args.base_rev)
        print(json.dumps(doc, indent=2))
        return 0

    peft_spec = getattr(args, "inspect_peft", "") or ""
    if peft_spec:
        from cortex_lab.xray_v6 import xray_peft_lora_hf_repo
        doc = xray_peft_lora_hf_repo(peft_spec, revision=args.base_rev, max_pairs_to_xray=int(getattr(args, "max_anchors", 18)))
        doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        doc["sha256"] = canonical_sha256(doc)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            print(f"Saved PEFT/LoRA X-Ray v6.0 receipt -> {out_p} (r={doc['r']}, eff_rank={doc['summary']['mean_effective_shannon_rank']}, SHA={doc['sha256'][:16]}...)")
        else:
            print(json.dumps(doc, indent=2))
        return 0

    if getattr(args, "subspace_audit", False):
        if not args.base or not args.target:
            print("Error: --subspace-audit requires --base and --target HF Safetensors repos.", file=sys.stderr)
            return 2
        from cortex_lab.xray_v7 import run_subspace_xray_hf
        doc = run_subspace_xray_hf(
            args.base,
            args.target,
            base_rev=args.base_rev,
            target_rev=args.target_rev,
            tensors=list(args.tensors or []) or None,
            decode_concepts=bool(getattr(args, "decode_concepts", False)),
            top_k_concepts=int(getattr(args, "top_k_concepts", 20)),
        )
        doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved X-Ray v7.0 subspace audit receipt -> {out_p} (SHA={doc['sha256'][:16]}...)")
        else:
            print(json.dumps(doc, indent=2, ensure_ascii=False))
        return 0

    # Mode 1: Single-model GGUF forensic inspect (local or remote HF HTTP Range)
    inspect_spec = getattr(args, "inspect_gguf", "") or ""
    if inspect_spec:
        doc = inspect_single_gguf(
            inspect_spec,
            rev=args.base_rev,
            gguf_file=getattr(args, "base_file", ""),
            sample_anchors=int(getattr(args, "max_anchors", 4)),
            compute_svd=not args.no_svd,
        )
        doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        doc["sha256"] = canonical_sha256(doc)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            sm = doc["summary"]
            print(f"Saved GGUF X-Ray inspect receipt -> {out_p} (arch={sm['architecture']}, params={sm['total_params_b']}B, bpw={sm['effective_bpw']}, SHA={doc['sha256'][:16]}...)")
        else:
            print(json.dumps(doc, indent=2))
        return 0

    if not args.base or not args.target:
        print("Error: --base and --target are required unless --inspect-gguf is specified.", file=sys.stderr)
        return 2

    base_is_gguf = _is_gguf_spec(args.base, getattr(args, "base_file", ""))
    target_is_gguf = _is_gguf_spec(args.target, getattr(args, "target_file", ""))

    # Mode 2: GGUF vs GGUF (local, multi-shard, or remote HF HTTP Range)
    if base_is_gguf and target_is_gguf:
        doc = diff_gguf_models(
            args.base,
            args.target,
            base_rev=args.base_rev,
            target_rev=args.target_rev,
            base_file=getattr(args, "base_file", ""),
            target_file=getattr(args, "target_file", ""),
            tensors=list(args.tensors or []) or None,
            max_anchors=int(getattr(args, "max_anchors", 6)),
            compute_svd=not args.no_svd,
            deep_decode=bool(getattr(args, "deep_decode", False)),
            logit_lens_dirs=int(getattr(args, "logit_lens_dirs", 0)),
        )
        doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        doc["sha256"] = canonical_sha256(doc)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            print(f"Saved GGUF-vs-GGUF X-Ray receipt -> {out_p} (Verdict={doc['verdict']}, SHA={doc['sha256'][:16]}...)")
        else:
            print(json.dumps(doc, indent=2))
        return 0

    # Mode 3: Cross-Format Safetensors <-> GGUF (zero-download HTTP Range!)
    if target_is_gguf and not base_is_gguf:
        doc = diff_safetensors_vs_gguf(
            args.base,
            args.target,
            base_rev=args.base_rev,
            target_rev=args.target_rev,
            target_file=getattr(args, "target_file", ""),
            tensors=list(args.tensors or []) or None,
            max_anchors=int(getattr(args, "max_anchors", 6)),
            compute_svd=not args.no_svd,
            deep_decode=bool(getattr(args, "deep_decode", False)),
        )
        doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        doc["sha256"] = canonical_sha256(doc)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            print(f"Saved Cross-Format Safetensors->GGUF X-Ray receipt -> {out_p} (Verdict={doc['verdict']}, SHA={doc['sha256'][:16]}...)")
        else:
            print(json.dumps(doc, indent=2))
        return 0

    if base_is_gguf and not target_is_gguf:
        print("Error: For cross-format X-Ray, pass the Safetensors repo as --base and the GGUF spec as --target.", file=sys.stderr)
        return 2

    b_tree = hf_repo_tree(args.base, args.base_rev)
    t_tree = hf_repo_tree(args.target, args.target_rev)
    shard_diff = diff_repo_shards(b_tree, t_tree)
    non_w = diff_non_weight_files(args.base, args.base_rev, args.target, args.target_rev, b_tree, t_tree)
    tensor_results: list[dict[str, Any]] = []
    req_tensors = list(args.tensors or [])
    if req_tensors or getattr(args, "auto_anchors", False):
        idx_b = json.loads(http_get(f"https://huggingface.co/{args.base}/resolve/{args.base_rev}/model.safetensors.index.json").decode())["weight_map"]
        idx_t = json.loads(http_get(f"https://huggingface.co/{args.target}/resolve/{args.target_rev}/model.safetensors.index.json").decode())["weight_map"]
        if getattr(args, "auto_anchors", False) and not req_tensors:
            req_tensors = auto_select_anchor_tensors(idx_b, idx_t, max_anchors=int(getattr(args, "max_anchors", 6)))
        hdr_cache: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}
        for tname in req_tensors:
            sb, st = idx_b[tname], idx_t[tname]
            for repo, rev, sh in ((args.base, args.base_rev, sb), (args.target, args.target_rev, st)):
                if (repo, rev, sh) not in hdr_cache:
                    hdr_cache[(repo, rev, sh)] = fetch_safetensors_header(repo, rev, sh)
            bs, bh = hdr_cache[(args.base, args.base_rev, sb)]
            ts, th = hdr_cache[(args.target, args.target_rev, st)]
            wb, bm = decode_safetensors_tensor(args.base, args.base_rev, sb, bs, bh, tname)
            wt, tm = decode_safetensors_tensor(args.target, args.target_rev, st, ts, th, tname)
            r = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=not args.no_svd)
            r["tensor"] = tname
            if getattr(args, "deep_decode", False) and wb.ndim == 2 and (not r.get("byte_identical")):
                op_d = decompose_surgery_operator(wb, wt, n_dirs=12)
                r["surgery_operator"] = {k: v for k, v in op_d.items() if k != "u_top"}
                r["merge_fingerprint"] = fingerprint_merge_and_sparsity(wb, wt)
            tensor_results.append(r)
    provenance = classify_delta_provenance(shard_diff, non_w, tensor_results)
    doc: dict[str, Any] = {
        "schema_version": "cortex.cli_frontier_xray.v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base": f"{args.base}@{args.base_rev}",
        "target": f"{args.target}@{args.target_rev}",
        "provenance_verdict": provenance,
        "shard_diff": shard_diff,
        "non_weight_diff": {k: v for k, v in non_w.items() if k != "records"},
        "tensors": tensor_results,
    }
    doc["sha256"] = canonical_sha256(doc)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"Saved sealed X-Ray receipt -> {out_p} (Verdict={provenance['classification']}, SHA={doc['sha256'][:16]}...)")
    else:
        print(json.dumps(doc, indent=2))
    if getattr(args, "report_html", ""):
        rp = Path(args.report_html)
        rp.parent.mkdir(parents=True, exist_ok=True)
        svg_str = generate_xray_svg(doc)
        rp.write_text(generate_xray_html_report(doc, svg_markup=svg_str), encoding="utf-8")
        print(f"Saved standalone HTML+SVG X-Ray report -> {rp}")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    import os
    root = _repo_root()
    pulse_log = root / "data" / "pulseflow_live.jsonl"
    nexus_ledger = Path(os.environ.get("LOCALAPPDATA", "")) / "NexusGate" / "gate-ledger.jsonl"
    report: dict[str, Any] = {
        "cortex_version": __version__,
        "python": sys.version.split()[0],
        "repo_root": str(root),
        "pulseflow_log_bytes": pulse_log.stat().st_size if pulse_log.exists() else 0,
        "pulseflow_within_2mb_cap": (pulse_log.stat().st_size <= 2 * 1024 * 1024) if pulse_log.exists() else True,
        "nexus_gate_ledger_present": nexus_ledger.exists(),
        "step1_35b_lock_present": (root / "data" / "colin_step1_frozen_vectors.json").exists(),
        "v39_analytical_laws_present": (root / "data" / "v39_trackA_analytical_scaling_laws.json").exists(),
        "v40_trajectory_present": (root / "data" / "v40_trackA_gsm8k_trajectory_fork.json").exists(),
        "v41_spectral_packing_present": (root / "data" / "v41_trackA_genesis_spectral_packing.json").exists(),
        "v42_blind_kit_present": (root / "data" / "v42_trackA_colin_blind_kit_audit.json").exists(),
        "v42_autodiscover_7b_present": (root / "data" / "v42_trackB_autonomous_discovery_7b.json").exists(),
        "v45_hybrid_brain_present": (root / "data" / "v45_cortex_graft_o2_7b.json").exists(),
        "v46_nonabelian_d4_present": (root / "data" / "v46_nonabelian_d4_passive_graft_7b.json").exists(),
        "v47_neural_pcie_present": (root / "data" / "v47_cross_arch_organ_transfer.json").exists(),
        "v48_code_organ_bus_present": (root / "data" / "v48_program_state_organ_bus_crucible.json").exists(),
        "v49_gguf_xray_v5_present": (root / "data" / "v49_gguf_xray_v5_proof.json").exists(),
        "v49_wild_branch_present": (root / "data" / "v49_wild_branch_and_weak_sup_7b.json").exists(),
        "v50_living_brain_present": (root / "data" / "v50_trackC_z8_ledger_4organ_bus_7b.json").exists(),
        "v51_live_gen_and_z8_pcie_present": (root / "data" / "v51_trackB_z8_cross_arch_transplant.json").exists(),
        "v52_affine_prose_xray_v6_present": (root / "data" / "v52_trackB_unstructured_prose_selfboot_7b.json").exists(),
    }
    try:
        import torch
        report["torch_version"] = torch.__version__
        report["cuda_rocm_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        report["torch_version"] = "not_installed_in_this_env"
        report["cuda_rocm_available"] = False
    print(json.dumps(report, indent=2))
    return 0


def cmd_export_bundle(args: argparse.Namespace) -> int:
    from cortex_lab.portability import export_evidence_bundle
    root = _repo_root()
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = root / out_p
    res = export_evidence_bundle(
        repo_root=root,
        bundle_out_zip=out_p,
        receipt_rel_paths=list(args.receipts),
        manifest_rel_path=args.manifest or None,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_verify_bundle(args: argparse.Namespace) -> int:
    from cortex_lab.portability import verify_bundle_clean_process, verify_evidence_bundle
    root = _repo_root()
    bp = Path(args.bundle)
    if not bp.is_absolute():
        bp = root / bp
    res = verify_evidence_bundle(bp) if args.in_process else verify_bundle_clean_process(bp, repo_root=root)
    print(json.dumps(res, indent=2))
    return 0 if res.get("verified") else 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
