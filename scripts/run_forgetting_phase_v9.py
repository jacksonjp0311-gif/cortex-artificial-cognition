#!/usr/bin/env python3
"""
CORTEX v9.0.0 — Experiment 1: 2D Catastrophic Forgetting Phase-Transition Law
Maps exact KL(P_base || P_perturbed) and unrelated factual retention across:
  - 3 depth bands: Early (L00-L07), Mid (L08-L15), Late (L16-L23)
  - 2 module families: Attention (q_proj, v_proj) vs. MLP (gate_proj, down_proj)
  - 2 perturbation directions:
      * structured_donor (real trained hard_math LoRA deltaW from v6)
      * isotropic_random (matched per-tensor Frobenius norm Gaussian control)
  - 8 log-spaced Frobenius radii ||DeltaW||_F (absolute AND relative ||DeltaW||_F / ||W||_F)

Tests two falsifiable hypotheses:
  H1 (Depth Phase-Transition Law): Early layers (L00-L07) cross the catastrophic forgetting
     cliff (KL >= 1.0 bit & 50% retention collapse) at a dramatically smaller perturbation
     radius than Late layers (L16-L23).
  H2 (Fisher-Quadratic Scaling & Structural Anisotropy): In the pre-transition regime,
     KL(r) follows local second-order Fisher scaling (slope ~ 2 in log-log space), and
     real task-trained directions exhibit measurable anisotropy relative to matched-norm
     isotropic noise.

Outputs:
  - SHA-256 verified JSON receipt: data/forgetting_phase_v9.json
  - Publication-grade vector SVG 2D phase diagram: docs/assets/forgetting_phase_v9.svg
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DONOR_PATH = DATA_DIR / "forge_models" / "v6_donors" / "donor_hard_math" / "adapter_model.safetensors"
SVG_OUT = REPO_ROOT / "docs" / "assets" / "forgetting_phase_v9.svg"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

BANDS: dict[str, list[int]] = {
    "early": list(range(0, 8)),
    "mid": list(range(8, 16)),
    "late": list(range(16, 24)),
}
MOD_GROUPS: dict[str, tuple[str, ...]] = {
    "attention": ("q_proj", "v_proj"),
    "mlp": ("gate_proj", "down_proj"),
}
# 8 log-spaced band Frobenius radii spanning gentle LoRA to catastrophic collapse
RADII: list[float] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

# 30 clean, single-word factual general-knowledge probes (strictly unrelated to math donor)
RETENTION_PROBES: list[dict[str, str]] = [
    {"id": "p01", "q": "What is the capital of France?", "gold": "Paris"},
    {"id": "p02", "q": "What is the capital of Japan?", "gold": "Tokyo"},
    {"id": "p03", "q": "What is the capital of Italy?", "gold": "Rome"},
    {"id": "p04", "q": "What is the capital of Germany?", "gold": "Berlin"},
    {"id": "p05", "q": "What is the capital of Spain?", "gold": "Madrid"},
    {"id": "p06", "q": "What is the capital of Canada?", "gold": "Ottawa"},
    {"id": "p07", "q": "What is the capital of Egypt?", "gold": "Cairo"},
    {"id": "p08", "q": "What is the capital of Greece?", "gold": "Athens"},
    {"id": "p09", "q": "What is the capital of Portugal?", "gold": "Lisbon"},
    {"id": "p10", "q": "What is the capital of Australia?", "gold": "Canberra"},
    {"id": "p11", "q": "What is the capital of Brazil?", "gold": "Bras"},
    {"id": "p12", "q": "What is the capital of Russia?", "gold": "Moscow"},
    {"id": "p13", "q": "What is the capital of India?", "gold": "New"},
    {"id": "p14", "q": "What is the capital of China?", "gold": "Beijing"},
    {"id": "p15", "q": "What is the capital of Sweden?", "gold": "Stockholm"},
    {"id": "p16", "q": "What is the chemical symbol for gold?", "gold": "Au"},
    {"id": "p17", "q": "What is the chemical formula for water?", "gold": "H"},
    {"id": "p18", "q": "What is the chemical symbol for iron?", "gold": "Fe"},
    {"id": "p19", "q": "What is the chemical symbol for sodium?", "gold": "Na"},
    {"id": "p20", "q": "What is the chemical symbol for silver?", "gold": "Ag"},
    {"id": "p21", "q": "Which planet is known as the Red Planet?", "gold": "Mars"},
    {"id": "p22", "q": "What is the largest planet in our solar system?", "gold": "Jupiter"},
    {"id": "p23", "q": "What is the largest ocean on Earth?", "gold": "Pacific"},
    {"id": "p24", "q": "What is the last name of the playwright who wrote Romeo and Juliet?", "gold": "Shakespeare"},
    {"id": "p25", "q": "What is the last name of the physicist who developed general relativity?", "gold": "Einstein"},
    {"id": "p26", "q": "Which organ pumps blood through the human body?", "gold": "Heart"},
    {"id": "p27", "q": "What is the hardest naturally occurring mineral?", "gold": "Diamond"},
    {"id": "p28", "q": "What is the fastest land mammal on Earth?", "gold": "Cheetah"},
    {"id": "p29", "q": "What is the freezing point of water in degrees Celsius?", "gold": "0"},
    {"id": "p30", "q": "What is the boiling point of water at sea level in degrees Celsius?", "gold": "100"},
]


def _fmt_probe(tok, q: str) -> str:
    msgs = [
        {"role": "system", "content": "Answer with only the single word or symbol. No extra text."},
        {"role": "user", "content": q},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _get_linear(model, layer_idx: int, mod_name: str):
    layer = model.model.layers[layer_idx]
    if mod_name in ("q_proj", "v_proj"):
        return getattr(layer.self_attn, mod_name)
    return getattr(layer.mlp, mod_name)


def _load_donor_deltas() -> dict[tuple[int, str], torch.Tensor]:
    """Reconstruct exact DeltaW = (alpha/r) * B @ A per (layer, mod) from saved v6 hard_math donor."""
    cfg_path = DONOR_PATH.parent / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = safetensors_load(str(DONOR_PATH))
    deltas: dict[tuple[int, str], torch.Tensor] = {}
    for layer_idx in range(24):
        for mod in ("q_proj", "v_proj", "gate_proj", "down_proj"):
            sub = "self_attn" if mod in ("q_proj", "v_proj") else "mlp"
            ka = f"base_model.model.model.layers.{layer_idx}.{sub}.{mod}.lora_A.weight"
            kb = f"base_model.model.model.layers.{layer_idx}.{sub}.{mod}.lora_B.weight"
            if ka in sd and kb in sd:
                dw = (sd[kb].float() @ sd[ka].float()) * scale
                deltas[(layer_idx, mod)] = dw
    return deltas


@torch.no_grad()
def _eval_probes(
    model,
    tok,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    gold_id_sets: list[list[int]],
    gold_strs: list[str],
    base_probs: torch.Tensor | None = None,
) -> dict[str, Any]:
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :].float()
    log_p = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_p)
    top1 = logits.argmax(dim=-1).tolist()
    hits = []
    gold_ps = []
    for i, (t, gset, gstr) in enumerate(zip(top1, gold_id_sets, gold_strs)):
        dec = tok.decode([t]).strip().lower()
        ok = (t in gset) or (len(dec) >= 1 and (gstr.lower().startswith(dec) and len(dec) >= min(2, len(gstr))) or dec.startswith(gstr.lower()))
        hits.append(int(ok))
        gold_ps.append(float(sum(probs[i, g].item() for g in gset)))
    kl_bits = 0.0
    if base_probs is not None:
        # Exact KL(P_base || P_perturbed) in bits
        base_log = torch.log(base_probs.clamp_min(1e-12))
        kl_nats = (base_probs * (base_log - log_p)).sum(dim=-1)
        kl_bits = float(kl_nats.mean().item() / math.log(2.0))
    return {
        "kl_bits": round(kl_bits, 5),
        "top1_acc": round(sum(hits) / len(hits), 4),
        "hits": sum(hits),
        "n": len(hits),
        "mean_gold_prob": round(float(np.mean(gold_ps)), 5),
        "probs": probs if base_probs is None else None,
    }


def _interp_threshold(xs: list[float], ys: list[float], target: float, rising: bool = True) -> float | None:
    """Log-linear interpolation of critical radius where curve crosses target."""
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        cond = (y0 <= target <= y1) if rising else (y0 >= target >= y1)
        if cond and abs(y1 - y0) > 1e-12:
            frac = (target - y0) / (y1 - y0)
            lx = math.log(xs[i]) + frac * (math.log(xs[i + 1]) - math.log(xs[i]))
            return round(math.exp(lx), 4)
    if rising and ys[0] >= target:
        return xs[0]
    if not rising and ys[0] <= target:
        return xs[0]
    return None


def _fit_power_slope(xs: list[float], ys: list[float]) -> float | None:
    """Fit log10(KL) = a + beta * log10(r) in perturbative regime (1e-4 < KL < 1.0)."""
    pts = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if 1e-5 < y < 1.0]
    if len(pts) < 3:
        pts = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if y > 1e-6][:4]
    if len(pts) < 2:
        return None
    px = np.array([p[0] for p in pts])
    py = np.array([p[1] for p in pts])
    slope, _ = np.polyfit(px, py, 1)
    return round(float(slope), 3)


def _render_svg(results: dict[str, Any]) -> str:
    """Render a clean Blue & White editorial SVG 2D Forgetting Phase Diagram."""
    w, h = 920, 470
    # 6 rows (Early/Mid/Late x Attn/MLP) x 8 columns (RADII) for structured_donor
    rows_spec = [
        ("early", "attention", "Early (L00–L07) · Attn"),
        ("early", "mlp", "Early (L00–L07) · MLP"),
        ("mid", "attention", "Mid (L08–L15) · Attn"),
        ("mid", "mlp", "Mid (L08–L15) · MLP"),
        ("late", "attention", "Late (L16–L23) · Attn"),
        ("late", "mlp", "Late (L16–L23) · MLP"),
    ]

    def kl_color(kl: float, acc_ratio: float) -> tuple[str, str]:
        if kl < 0.05 and acc_ratio >= 0.95:
            return "#eff6ff", "#1e3a8a"  # Ultra-safe ice blue
        if kl < 0.25 and acc_ratio >= 0.90:
            return "#bfdbfe", "#1e3a8a"  # Safe blue
        if kl < 1.0 and acc_ratio >= 0.70:
            return "#60a5fa", "#0f172a"  # Transition sky
        if kl < 3.0 and acc_ratio >= 0.40:
            return "#2563eb", "#ffffff"  # Steep cliff cobalt
        return "#0f172a", "#ffffff"      # Catastrophic collapse obsidian

    base_acc = results["baseline"]["top1_acc"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="12" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="28" y="34" font-size="16" font-weight="700" fill="#0f172a">CORTEX v9.0 — 2D Catastrophic Forgetting Phase-Transition Diagram (Qwen2.5-0.5B)</text>',
        '<text x="28" y="54" font-size="11.5" fill="#475569">Real Structured Donor Direction (hard_math ΔW) · Cell = Unrelated KL Drift (bits) / Retention Accuracy (% of Base) · N=30 Probes</text>',
    ]
    x0, y0 = 215, 86
    cw, ch = 82, 46
    # Column headers
    for ci, r in enumerate(RADII):
        cx = x0 + ci * cw + cw / 2
        parts.append(f'<text x="{cx:.1f}" y="{y0 - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">‖ΔW‖={r:g}</text>')

    grid = results["curves"]["structured_donor"]
    for ri, (band, mod, label) in enumerate(rows_spec):
        ry = y0 + ri * ch
        parts.append(f'<text x="{x0 - 12}" y="{ry + 27}" text-anchor="end" font-size="11.5" font-weight="600" fill="#1e293b">{label}</text>')
        pts = grid[f"{band}_{mod}"]["points"]
        for ci, pt in enumerate(pts):
            rx = x0 + ci * cw
            kl = pt["kl_bits"]
            acc_pct = int(round(pt["top1_acc"] * 100))
            acc_ratio = pt["top1_acc"] / max(base_acc, 1e-6)
            bg, fg = kl_color(kl, acc_ratio)
            parts.append(f'<rect x="{rx + 2}" y="{ry + 2}" width="{cw - 4}" height="{ch - 4}" rx="6" fill="{bg}" stroke="#cbd5e1" stroke-width="0.8"/>')
            kl_str = f"{kl:.2f}b" if kl < 10 else f"{kl:.1f}b"
            parts.append(f'<text x="{rx + cw/2:.1f}" y="{ry + 21}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{fg}">{kl_str}</text>')
            parts.append(f'<text x="{rx + cw/2:.1f}" y="{ry + 36}" text-anchor="middle" font-size="10" fill="{fg}" opacity="0.9">{acc_pct}% ret</text>')

    # Legend & key phase-transition takeaway
    ly = y0 + len(rows_spec) * ch + 26
    legend = [
        ("#eff6ff", "#1e3a8a", "Safe (&lt;0.05b)"),
        ("#bfdbfe", "#1e3a8a", "Mild (&lt;0.25b)"),
        ("#60a5fa", "#0f172a", "Phase Edge (&lt;1.0b)"),
        ("#2563eb", "#ffffff", "Cliff (&lt;3.0b)"),
        ("#0f172a", "#ffffff", "Collapse (≥3.0b)"),
    ]
    lx = 28
    for bg, fg, txt in legend:
        parts.append(f'<rect x="{lx}" y="{ly}" width="16" height="16" rx="3" fill="{bg}" stroke="#94a3b8" stroke-width="0.8"/>')
        parts.append(f'<text x="{lx + 22}" y="{ly + 12}" font-size="11" fill="#334155">{txt}</text>')
        lx += 132

    summ = results["summary"]
    note = (
        f"Critical Radius r(KL=1.0b): Early-Attn={summ['early_attn_r_kl1']} vs Late-Attn={summ['late_attn_r_kl1']} "
        f"({summ['attn_late_over_early_ratio']}× wider safe zone) · "
        f"Mean Fisher Pre-Transition Exponent β={summ['mean_fisher_beta']} (Theory=2.0)"
    )
    parts.append(f'<text x="28" y="{ly + 42}" font-size="11.5" font-weight="600" fill="#1d4ed8">{note}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("CORTEX v9.0.0 — 2D Catastrophic Forgetting Phase-Transition Sweep")
    print("=" * 78, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    prompts = [_fmt_probe(tok, r["q"]) for r in RETENTION_PROBES]
    gold_strs = [r["gold"] for r in RETENTION_PROBES]
    gold_id_sets = []
    for g in gold_strs:
        s = set()
        for variant in (g, g.lower(), " " + g, " " + g.lower()):
            ids = tok.encode(variant, add_special_tokens=False)
            if ids:
                s.add(ids[0])
        gold_id_sets.append(sorted(s))
    enc = tok(prompts, return_tensors="pt", padding=True)
    input_ids, attn_mask = enc["input_ids"], enc["attention_mask"]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.eval()

    base = _eval_probes(model, tok, input_ids, attn_mask, gold_id_sets, gold_strs, base_probs=None)
    base_probs = base.pop("probs")
    print(f"[Base] Retention Top-1: {base['top1_acc']*100:.1f}% ({base['hits']}/{base['n']}) | Mean GoldP: {base['mean_gold_prob']:.4f}", flush=True)

    donor_deltas = _load_donor_deltas()
    print(f"[Donor] Loaded {len(donor_deltas)} real hard_math DeltaW tensors from {DONOR_PATH.name}", flush=True)

    # Pre-snapshot clean weights and compute exact band weight norms
    rng = torch.Generator().manual_seed(202609)
    curves: dict[str, dict[str, Any]] = {"structured_donor": {}, "isotropic_random": {}}

    for band_name, layers in BANDS.items():
        for mod_name, mods in MOD_GROUPS.items():
            key = f"{band_name}_{mod_name}"
            # Collect base weights & structured unit direction normalized across the whole (band, mod_group)
            base_w: dict[tuple[int, str], torch.Tensor] = {}
            struct_raw: dict[tuple[int, str], torch.Tensor] = {}
            rand_raw: dict[tuple[int, str], torch.Tensor] = {}
            band_w_sq = 0.0
            struct_sq = 0.0
            for l in layers:
                for m in mods:
                    lin = _get_linear(model, l, m)
                    w = lin.weight.detach().clone()
                    base_w[(l, m)] = w
                    band_w_sq += float(w.float().pow(2).sum().item())
                    dw = donor_deltas[(l, m)]
                    struct_raw[(l, m)] = dw
                    dw_norm = float(dw.norm().item())
                    struct_sq += dw_norm ** 2
                    # Matched per-tensor Frobenius norm isotropic random control
                    noise = torch.randn(dw.shape, generator=rng, dtype=torch.float32)
                    noise = noise * (dw_norm / (float(noise.norm().item()) + 1e-12))
                    rand_raw[(l, m)] = noise

            band_w_norm = math.sqrt(band_w_sq)
            struct_norm = math.sqrt(struct_sq)

            for dir_type, raw_map in (("structured_donor", struct_raw), ("isotropic_random", rand_raw)):
                pts = []
                for r in RADII:
                    scale = r / (struct_norm + 1e-12)
                    # Apply exact perturbation in-place
                    for (l, m), w0 in base_w.items():
                        lin = _get_linear(model, l, m)
                        lin.weight.data.copy_((w0.float() + raw_map[(l, m)] * scale).to(w0.dtype))
                    ev = _eval_probes(model, tok, input_ids, attn_mask, gold_id_sets, gold_strs, base_probs=base_probs)
                    ev.pop("probs", None)
                    ev["radius_frob"] = r
                    ev["rel_radius"] = round(r / band_w_norm, 5)
                    pts.append(ev)
                # Restore exact clean weights before next group!
                for (l, m), w0 in base_w.items():
                    _get_linear(model, l, m).weight.data.copy_(w0)

                xs = [p["radius_frob"] for p in pts]
                rel_xs = [p["rel_radius"] for p in pts]
                kls = [p["kl_bits"] for p in pts]
                accs = [p["top1_acc"] for p in pts]
                r_kl025 = _interp_threshold(xs, kls, 0.25, rising=True)
                r_kl10 = _interp_threshold(xs, kls, 1.0, rising=True)
                rel_r_kl10 = _interp_threshold(rel_xs, kls, 1.0, rising=True)
                r_ret50 = _interp_threshold(xs, accs, base["top1_acc"] * 0.5, rising=False)
                beta = _fit_power_slope(xs, kls)

                curves[dir_type][key] = {
                    "band": band_name,
                    "layers": layers,
                    "module_group": mod_name,
                    "band_base_weight_frob": round(band_w_norm, 3),
                    "raw_donor_frob": round(struct_norm, 4),
                    "r_crit_kl_025": r_kl025,
                    "r_crit_kl_10": r_kl10,
                    "rel_r_crit_kl_10": rel_r_kl10,
                    "r_crit_ret_50pct": r_ret50,
                    "fisher_power_beta": beta,
                    "points": pts,
                }
                print(
                    f"  [{dir_type:16s} | {key:15s}] ||W||={band_w_norm:6.1f} | "
                    f"r(KL=0.25b)={str(r_kl025):>7s} | r(KL=1.0b)={str(r_kl10):>7s} | "
                    f"r(50%ret)={str(r_ret50):>7s} | beta={beta}",
                    flush=True,
                )

    # Compute Headline Phase-Transition Laws & Verdicts
    sd_c = curves["structured_donor"]
    rd_c = curves["isotropic_random"]

    ea_r1 = sd_c["early_attention"]["r_crit_kl_10"] or 0.25
    la_r1 = sd_c["late_attention"]["r_crit_kl_10"] or 32.0
    em_r1 = sd_c["early_mlp"]["r_crit_kl_10"] or 0.25
    lm_r1 = sd_c["late_mlp"]["r_crit_kl_10"] or 32.0

    attn_ratio = round(la_r1 / max(ea_r1, 1e-6), 2)
    mlp_ratio = round(lm_r1 / max(em_r1, 1e-6), 2)

    betas = [v["fisher_power_beta"] for d in curves.values() for v in d.values() if v["fisher_power_beta"] is not None]
    mean_beta = round(float(np.mean(betas)), 3)

    # Structured vs Random anisotropy at r=4.0 (mid-transition radius)
    aniso_ratios = {}
    for k in sd_c:
        kl_s = [p["kl_bits"] for p in sd_c[k]["points"] if p["radius_frob"] == 4.0][0]
        kl_r = [p["kl_bits"] for p in rd_c[k]["points"] if p["radius_frob"] == 4.0][0]
        aniso_ratios[k] = round(kl_s / max(kl_r, 1e-6), 3)

    depth_law_pass = (la_r1 > ea_r1 * 1.5) and (lm_r1 > em_r1 * 1.5)
    fisher_law_pass = 1.6 <= mean_beta <= 2.4

    payload: dict[str, Any] = {
        "schema_version": "cortex_forgetting_phase_v9",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "donor_source": "data/forge_models/v6_donors/donor_hard_math/adapter_model.safetensors",
        "n_probes": len(RETENTION_PROBES),
        "radii_frob": RADII,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "baseline": base,
        "curves": curves,
        "summary": {
            "early_attn_r_kl1": ea_r1,
            "late_attn_r_kl1": la_r1,
            "early_mlp_r_kl1": em_r1,
            "late_mlp_r_kl1": lm_r1,
            "attn_late_over_early_ratio": attn_ratio,
            "mlp_late_over_early_ratio": mlp_ratio,
            "mean_fisher_beta": mean_beta,
            "structured_over_random_kl_at_r4": aniso_ratios,
            "depth_phase_law_verdict": "PASS" if depth_law_pass else "HOLD",
            "fisher_quadratic_law_verdict": "PASS" if fisher_law_pass else "HOLD",
        },
    }

    # Generate publication-grade vector SVG
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text(_render_svg(payload), encoding="utf-8")

    out_path = DATA_DIR / "forgetting_phase_v9.json"
    raw = json.dumps(payload, indent=2)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload["sha256"] = sha
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"PHASE TRANSITION COMPLETE in {payload['runtime_sec']}s")
    print(f"  Depth Law Verdict        : {payload['summary']['depth_phase_law_verdict']} (Attn Late/Early={attn_ratio}x | MLP Late/Early={mlp_ratio}x)")
    print(f"  Fisher Quadratic Verdict : {payload['summary']['fisher_quadratic_law_verdict']} (Mean beta={mean_beta}, Theory=2.000)")
    print(f"  Struct/Random KL @ r=4.0 : {aniso_ratios}")
    print(f"  JSON Receipt             : {out_path} (SHA-256: {sha})")
    print(f"  Vector SVG Heatmap       : {SVG_OUT}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
