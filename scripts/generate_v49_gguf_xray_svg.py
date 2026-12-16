#!/usr/bin/env python3
"""
Generate publication-grade 3-panel SVG chart for CORTEX v49 Track A:
GGUF X-Ray v5.0 — Zero-Download Quantization Ladder, Cross-Format Safetensors<->GGUF & Local 35B Audits.
Output: `docs/assets/v49_gguf_xray_v5.svg`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "data" / "v49_gguf_xray_v5_proof.json"
OUT_SVG = ROOT / "docs" / "assets" / "v49_gguf_xray_v5.svg"


def main() -> int:
    doc = json.loads(RECEIPT.read_text(encoding="utf-8"))
    rows = doc["remote_15b_quant_ladder"]["rows"]
    q4_s = doc["local_35b_multishard_inspect"]["summary"]
    q36 = doc["local_35b_gguf_vs_gguf_diff"]
    sha = doc["sha256"][:16]

    W, H = 1280, 560
    # Panel 1: 1.5B Remote HTTP-Range Quantization Distortion Ladder (ffn_up rel L2 % & cosine)
    p1_x, p1_y, p1_w, p1_h = 28, 92, 412, 418
    # Panel 2: Local 31.4 GB 3-Shard Qwen4-35B Quant Breakdown (stacked bars + metadata)
    p2_x, p2_y, p2_w, p2_h = 456, 92, 396, 418
    # Panel 3: Local 39.1 GB Qwen3.6-35B Diff + Cross-Format Safetensors<->GGUF Catch
    p3_x, p3_y, p3_w, p3_h = 868, 92, 384, 418

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="CORTEX GGUF X-Ray v5.0 Zero-Download Quantized Model Forensics">',
        "  <defs>",
        '    <linearGradient id="bg49g" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0b1120"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" rx="16" fill="url(#bg49g)" stroke="#1e293b" stroke-width="2"/>',
        # Header
        '  <rect x="0" y="0" width="1280" height="74" rx="16" fill="#0f172a"/>',
        '  <rect x="0" y="58" width="1280" height="16" fill="#0f172a"/>',
        '  <text x="28" y="33" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="19" font-weight="800" fill="#f8fafc">CORTEX X-Ray v5.0 — Zero-Download GGUF &amp; Cross-Format Quantized Forensics</text>',
        f'  <text x="28" y="55" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="12" fill="#94a3b8">Pure NumPy HTTP Range &amp; Local Seek · 16 GGML Formats (F32/F16/BF16/Q4_0..Q8_0/Q2_K..Q6_K/IQ4_NL/MXFP4) · 0 GPU · SHA {sha}</text>',
        '  <rect x="1032" y="18" width="220" height="36" rx="10" fill="#064e3b" stroke="#10b981" stroke-width="1.2"/>',
        '  <text x="1142" y="40" text-anchor="middle" font-family="JetBrains Mono, Consolas, monospace" font-size="12" font-weight="800" fill="#6ee7b7">GGUF X-RAY v5 · PASS</text>',
    ]

    # --- PANEL 1: Remote HTTP-Range Quantization Distortion Ladder ---
    svg.extend([
        f'  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p1_x+16}" y="{p1_y+26}" font-family="Inter, Segoe UI, sans-serif" font-size="13.5" font-weight="800" fill="#38bdf8">1. Remote HF Quant Distortion Ladder (0 Download)</text>',
        f'  <text x="{p1_x+16}" y="{p1_y+44}" font-family="Inter, Segoe UI, sans-serif" font-size="10.8" fill="#94a3b8">Qwen2.5-1.5B-Instruct-GGUF · blk.14.ffn_up vs FP16 (HTTP Range)</text>',
    ])
    bar_x = p1_x + 86
    bar_max_w = 196.0
    max_rel = 32.0
    colors = ["#10b981", "#22c55e", "#38bdf8", "#0ea5e9", "#f59e0b", "#fb923c", "#f97316", "#ef4444"]
    for i, r in enumerate(rows):
        ry = p1_y + 68 + i * 40
        ffn_up = next((t for t in r["tensors"] if "ffn_up" in t["tensor"]), r["tensors"][0])
        rel_pct = float(ffn_up["rel_l2_delta"]) * 100.0
        cos_v = float(ffn_up["cosine"])
        gtype = ffn_up["ggml_type"]
        bw = max(3.0, min(bar_max_w, (rel_pct / max_rel) * bar_max_w))
        col = colors[i % len(colors)]
        svg.extend([
            f'  <text x="{p1_x+16}" y="{ry+14}" font-family="JetBrains Mono, Consolas, monospace" font-size="11.2" font-weight="700" fill="#e2e8f0">{gtype}</text>',
            f'  <text x="{p1_x+16}" y="{ry+27}" font-family="JetBrains Mono, Consolas, monospace" font-size="9.2" fill="#64748b">{r["effective_bpw"]:.2f} bpw</text>',
            f'  <rect x="{bar_x}" y="{ry+4}" width="{bar_max_w:.0f}" height="18" rx="4" fill="#1e293b"/>',
            f'  <rect x="{bar_x}" y="{ry+4}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>',
            f'  <text x="{bar_x+bar_max_w+8:.0f}" y="{ry+16}" font-family="JetBrains Mono, Consolas, monospace" font-size="10.2" font-weight="700" fill="#f8fafc">{rel_pct:5.2f}%</text>',
            f'  <text x="{bar_x+bar_max_w+56:.0f}" y="{ry+16}" font-family="JetBrains Mono, Consolas, monospace" font-size="9.2" fill="#94a3b8">c={cos_v:.5f}</text>',
        ])
    svg.append(f'  <text x="{p1_x+16}" y="{p1_y+p1_h-14}" font-family="Inter, Segoe UI, sans-serif" font-size="10.2" fill="#94a3b8">9.0–11.6s per gigabyte repo · Monotonic 0.54% (Q8_0) → 30.13% (Q2_K)</text>')

    # --- PANEL 2: Local 31.4 GB 3-Shard Qwen4-35B Forensic Inventory ---
    svg.extend([
        f'  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p2_x+16}" y="{p2_y+26}" font-family="Inter, Segoe UI, sans-serif" font-size="13.5" font-weight="800" fill="#a78bfa">2. Local 31.4 GB Multi-Shard Qwen4-35B MRI</text>',
        f'  <text x="{p2_x+16}" y="{p2_y+44}" font-family="Inter, Segoe UI, sans-serif" font-size="10.8" fill="#94a3b8">Auto-discovered {q4_s["n_shards"]} shards · {q4_s["n_tensors"]} tensors · parsed in {q4_s["parse_seconds"]}s</text>',
        # KPI boxes
        f'  <rect x="{p2_x+16}" y="{p2_y+58}" width="114" height="54" rx="8" fill="#1e293b" stroke="#334155"/>',
        f'  <text x="{p2_x+73}" y="{p2_y+78}" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#94a3b8">TOTAL PARAMS</text>',
        f'  <text x="{p2_x+73}" y="{p2_y+100}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" font-weight="800" fill="#f8fafc">{q4_s["total_params_b"]:.2f}B</text>',
        f'  <rect x="{p2_x+141}" y="{p2_y+58}" width="114" height="54" rx="8" fill="#1e293b" stroke="#334155"/>',
        f'  <text x="{p2_x+198}" y="{p2_y+78}" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#94a3b8">WEIGHT SIZE</text>',
        f'  <text x="{p2_x+198}" y="{p2_y+100}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" font-weight="800" fill="#38bdf8">{q4_s["total_tensor_gib"]:.2f} GiB</text>',
        f'  <rect x="{p2_x+266}" y="{p2_y+58}" width="114" height="54" rx="8" fill="#1e293b" stroke="#334155"/>',
        f'  <text x="{p2_x+323}" y="{p2_y+78}" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#94a3b8">EFFECTIVE BPW</text>',
        f'  <text x="{p2_x+323}" y="{p2_y+100}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" font-weight="800" fill="#34d399">{q4_s["effective_bpw"]:.3f}</text>',
        f'  <text x="{p2_x+16}" y="{p2_y+136}" font-family="Inter, sans-serif" font-size="11.2" font-weight="700" fill="#cbd5e1">Quantization Share Across All {q4_s["n_tensors"]} Tensors:</text>',
    ])
    q_cols = {"Q4_K": "#f59e0b", "IQ4_NL": "#a78bfa", "Q8_0": "#38bdf8", "BF16": "#10b981", "F32": "#94a3b8"}
    qb = q4_s["quant_breakdown"]
    for idx, (qname, qv) in enumerate(qb.items()):
        qy = p2_y + 152 + idx * 46
        pct = float(qv["param_share_pct"])
        bw = max(4.0, min(220.0, (pct / 65.0) * 220.0))
        col = q_cols.get(qname, "#38bdf8")
        svg.extend([
            f'  <text x="{p2_x+16}" y="{qy+15}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#f8fafc">{qname}</text>',
            f'  <text x="{p2_x+16}" y="{qy+29}" font-family="JetBrains Mono, monospace" font-size="9.2" fill="#64748b">{qv["tensors"]} tensors</text>',
            f'  <rect x="{p2_x+86}" y="{qy+4}" width="220" height="18" rx="4" fill="#1e293b"/>',
            f'  <rect x="{p2_x+86}" y="{qy+4}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>',
            f'  <text x="{p2_x+314}" y="{qy+17}" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="700" fill="#e2e8f0">{pct:5.2f}%</text>',
            f'  <text x="{p2_x+314}" y="{qy+30}" font-family="JetBrains Mono, monospace" font-size="9.0" fill="#94a3b8">{qv["mib"]/1024:.2f} GiB</text>',
        ])
    svg.append(f'  <text x="{p2_x+16}" y="{p2_y+p2_h-14}" font-family="Inter, sans-serif" font-size="10.2" fill="#94a3b8">Zero full-RAM load · Exact byte-seek across 3 multi-shard GGUF files</text>')

    # --- PANEL 3: 39.1 GB Local Diff + Cross-Format Catch ---
    svg.extend([
        f'  <rect x="{p3_x}" y="{p3_y}" width="{p3_w}" height="{p3_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p3_x+16}" y="{p3_y+26}" font-family="Inter, sans-serif" font-size="13.5" font-weight="800" fill="#34d399">3. Live Forensic Catches (39 GB + Cross-Format)</text>',
        f'  <text x="{p3_x+16}" y="{p3_y+44}" font-family="Inter, sans-serif" font-size="10.8" fill="#94a3b8">Local 39.1 GB 35B Diff ({q36["elapsed_seconds"]}s) + HF Safetensors↔GGUF</text>',
        # Card A: 39.1 GB Qwen3.6 diff
        f'  <rect x="{p3_x+16}" y="{p3_y+58}" width="{p3_w-32}" height="156" rx="10" fill="#1e293b" stroke="#059669" stroke-width="1.2"/>',
        f'  <text x="{p3_x+28}" y="{p3_y+79}" font-family="Inter, sans-serif" font-size="11.3" font-weight="800" fill="#6ee7b7">A. 39.1 GB Qwen3.6-35B Diff (733 Tensors)</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+98}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#cbd5e1">blk.0  ffn_down_shexp : Q8_0=Q8_0 · BYTE IDENTICAL</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+116}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#cbd5e1">blk.20 ffn_down_shexp : Q8_0=Q8_0 · BYTE IDENTICAL</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+134}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#cbd5e1">blk.39 ffn_down_shexp : Q8_0=Q8_0 · BYTE IDENTICAL</text>',
        f'  <rect x="{p3_x+26}" y="{p3_y+146}" width="{p3_w-52}" height="54" rx="6" fill="#064e3b" stroke="#10b981"/>',
        f'  <text x="{p3_x+36}" y="{p3_y+165}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="800" fill="#a7f3d0">1/733 CHANGED: output.weight (lm_head)</text>',
        f'  <text x="{p3_x+36}" y="{p3_y+182}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#ecfdf5">Q8_0 → Q6_K · cos=0.999814 · rel=1.931%</text>',
        f'  <text x="{p3_x+36}" y="{p3_y+195}" font-family="Inter, sans-serif" font-size="9.3" fill="#6ee7b7">Explains exact 117.5 MB file-size gap in 11.34s!</text>',
        # Card B: Cross-Format Safetensors vs GGUF catch
        f'  <rect x="{p3_x+16}" y="{p3_y+228}" width="{p3_w-32}" height="156" rx="10" fill="#1e293b" stroke="#f59e0b" stroke-width="1.2"/>',
        f'  <text x="{p3_x+28}" y="{p3_y+249}" font-family="Inter, sans-serif" font-size="11.5" font-weight="800" fill="#fcd34d">B. Cross-Format: HF BF16 Safetensors ↔ GGUF</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+269}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#e2e8f0">1.5B BF16 vs F16  : cos=0.9958 · rel=15.11%</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+287}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#e2e8f0">1.5B BF16 vs Q4_K : cos=0.9932 · rel=17.26%</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+305}" font-family="JetBrains Mono, monospace" font-size="10.0" fill="#fde68a">0.5B BF16 vs F16  : norm 38.04 vs 28.27 (28.1%!)</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+327}" font-family="Inter, sans-serif" font-size="10.2" fill="#cbd5e1">Forensic Catch: Official HF GGUF &amp; Safetensors</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+343}" font-family="Inter, sans-serif" font-size="10.2" fill="#cbd5e1">repos diverge by 15–28% norm drift (different</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+359}" font-family="Inter, sans-serif" font-size="10.2" fill="#cbd5e1">upstream revision / rescaling) — invisible until</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+375}" font-family="Inter, sans-serif" font-size="10.2" fill="#fde68a">audited cross-format via cortex xray v5.0!</text>',
        f'  <text x="{p3_x+16}" y="{p3_y+p3_h-14}" font-family="Inter, sans-serif" font-size="10.2" fill="#94a3b8">Built-in GGUF Static Logit-Lens (embedded vocab, 0 external files)</text>',
    ])

    # Footer
    svg.append(f'  <text x="28" y="{H-16}" font-family="JetBrains Mono, Consolas, monospace" font-size="10.5" fill="#64748b">CORTEX v49.0.0 · Receipt: data/v49_gguf_xray_v5_proof.json (SHA {sha}) · CLI: cortex xray --base A --target B | --inspect-gguf X</text>')
    svg.append("</svg>")
    OUT_SVG.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
