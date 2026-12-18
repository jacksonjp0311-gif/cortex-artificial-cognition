#!/usr/bin/env python3
"""
CORTEX Living AI Understanding Progress Tracker Generator
=========================================================
Reads `data/ai_understanding_progress.json` (single source of truth) and writes:
  1. `docs/assets/ai_understanding_progress.svg` — Clean vector chart embedded natively in README.md
  2. `docs/progress.html`                        — Interactive GitHub Pages dashboard linked from README.md

Stdlib-only so it runs everywhere (local workstation + GitHub Actions CI).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "ai_understanding_progress.json"
SVG_OUT = REPO_ROOT / "docs" / "assets" / "ai_understanding_progress.svg"
HTML_OUT = REPO_ROOT / "docs" / "progress.html"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _truncate(text: str, max_len: int) -> str:
    t = " ".join(str(text).split())
    if len(t) <= max_len:
        return t
    cut = t[: max_len - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"


def render_svg(doc: dict[str, Any]) -> str:
    layers: list[dict[str, Any]] = doc["layers"]
    history: list[dict[str, Any]] = doc["history"]
    ver = doc["current_version"]
    mean_pct = sum(l["pct"] for l in layers) / len(layers)
    prev_mean = sum(l["prev"] for l in layers) / len(layers)
    mean_delta = mean_pct - prev_mean

    W = 1160
    H = 620
    # Left panel: 5 Layer bars (x=28..770), Right panel: Version Trajectory Sparkline + Rubric (x=792..1132)
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="CORTEX Map of Current AI Understanding ({_esc(ver)})">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#f8fafc"/>',
        '      <stop offset="100%" stop-color="#eef2ff"/>',
        "    </linearGradient>",
        '    <filter id="cardShadow" x="-2%" y="-4%" width="104%" height="112%">',
        '      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/>',
        "    </filter>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{W}" height="{H}" rx="16" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>',
        # Header band
        '  <rect x="0" y="0" width="1160" height="72" rx="16" fill="#0f172a"/>',
        '  <rect x="0" y="56" width="1160" height="16" fill="#0f172a"/>',
        '  <text x="28" y="33" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="20" font-weight="800" fill="#f8fafc">CORTEX Internal Engineering Milestone Rubric (Self-Tracked)</text>',
        f'  <text x="28" y="54" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="12" fill="#94a3b8">Release {_esc(ver)} · Self-tracked project rubric tied to SHA-256 receipts, null controls &amp; honest HOLD boundaries (0.13B → 2.8T MoE)</text>',
        # Right header pill: composite score
        '  <rect x="916" y="16" width="218" height="40" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
        '  <text x="930" y="32" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" font-weight="600" fill="#94a3b8">INTERNAL RUBRIC (5 LAYERS)</text>',
        f'  <text x="930" y="49" font-family="JetBrains Mono, Consolas, monospace" font-size="15" font-weight="800" fill="#38bdf8">{mean_pct:.1f}%</text>',
        f'  <text x="998" y="49" font-family="JetBrains Mono, Consolas, monospace" font-size="12" font-weight="700" fill="#34d399">(+{mean_delta:.1f}% in {_esc(ver)})</text>',
    ]

    # Left column: 5 Layer Cards
    card_x = 26
    card_w = 744
    card_h = 92
    gap_y = 11
    y0 = 90

    for idx, layer in enumerate(layers):
        cy = y0 + idx * (card_h + gap_y)
        pct = int(layer["pct"])
        prev = int(layer["prev"])
        delta = pct - prev
        col = layer["color"]
        tone = layer.get("tone", "success")
        badge_bg = "#ecfdf5" if tone == "success" else "#fffbeb"
        badge_fg = "#047857" if tone == "success" else "#b45309"
        badge_bd = "#a7f3d0" if tone == "success" else "#fde68a"

        bar_x = card_x + 16
        bar_w = card_w - 32
        bar_y = cy + 34
        bar_h = 13
        fill_w = max(4.0, bar_w * (pct / 100.0))
        prev_x = bar_x + bar_w * (prev / 100.0)

        holds_short = _truncate(layer.get("holds_short") or layer["holds"], 108)
        gaps_short = _truncate(layer.get("gaps_short") or layer["gaps"], 104)

        lines.extend(
            [
                f'  <rect x="{card_x}" y="{cy}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2" filter="url(#cardShadow)"/>',
                f'  <text x="{bar_x}" y="{cy + 22}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="13.5" font-weight="700" fill="#0f172a">{_esc(layer["name"])}</text>',
                # Status badge
                f'  <rect x="{card_x + 368}" y="{cy + 8}" width="246" height="20" rx="10" fill="{badge_bg}" stroke="{badge_bd}" stroke-width="1"/>',
                f'  <text x="{card_x + 491}" y="{cy + 21.5}" text-anchor="middle" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.0" font-weight="700" fill="{badge_fg}">{_esc(layer["status"])}</text>',
                # Percentage + delta (cleanly separated so SVG/PDF renderers never overlap tspan!)
                f'  <text x="{card_x + card_w - 64}" y="{cy + 22}" text-anchor="end" font-family="JetBrains Mono, Consolas, monospace" font-size="13.5" font-weight="800" fill="#0f172a">{pct}%</text>',
                f'  <text x="{card_x + card_w - 16}" y="{cy + 22}" text-anchor="end" font-family="JetBrains Mono, Consolas, monospace" font-size="11.0" font-weight="700" fill="#059669">(+{delta}%)</text>',
                # Progress bar track (dashed frontier)
                f'  <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="6.5" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>',
                f'  <rect x="{bar_x}" y="{bar_y}" width="{fill_w:.1f}" height="{bar_h}" rx="6.5" fill="{col}"/>',
                # Previous-version tick marker inside bar
                f'  <line x1="{prev_x:.1f}" y1="{bar_y - 2}" x2="{prev_x:.1f}" y2="{bar_y + bar_h + 2}" stroke="#ffffff" stroke-width="2" stroke-opacity="0.9"/>',
                # Concise Holds & Open Seam lines
                f'  <text x="{bar_x}" y="{cy + 65}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" fill="#334155"><tspan font-weight="700" fill="#0f172a">Holds:</tspan> {_esc(holds_short)}</text>',
                f'  <text x="{bar_x}" y="{cy + 81}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" fill="#64748b"><tspan font-weight="700" fill="#b45309">Open Seam:</tspan> {_esc(gaps_short)}</text>',
            ]
        )

    # Right column TOP: Version-over-Version Trajectory Chart (x=788..1134, y=90..372)
    rx = 788
    rw = 346
    ty = 90
    th = 282
    lines.extend(
        [
            f'  <rect x="{rx}" y="{ty}" width="{rw}" height="{th}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2" filter="url(#cardShadow)"/>',
            f'  <text x="{rx + 16}" y="{ty + 24}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="13" font-weight="800" fill="#0f172a">Version Trajectory (v16.5 → {_esc(ver)})</text>',
            f'  <text x="{rx + 16}" y="{ty + 40}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" fill="#64748b">Empirical progress across all 5 understanding layers</text>',
        ]
    )

    px0 = rx + 42
    px1 = rx + rw - 18
    py0 = ty + 56
    py1 = ty + th - 46
    pw = px1 - px0
    ph = py1 - py0

    # Grid lines 20..100%
    for gval in (20, 40, 60, 80, 100):
        gy = py1 - ph * ((gval - 20) / 80.0)
        lines.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{px0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="JetBrains Mono, Consolas, monospace" font-size="9.5" fill="#64748b">{gval}%</text>')

    n_h = max(len(history), 2)
    label_stride = max(1, (n_h + 6) // 7)
    for hi, hitem in enumerate(history):
        if hi == 0 or hi == n_h - 1 or (hi % label_stride == 0 and (n_h - 1 - hi) >= max(2, label_stride - 1)):
            hx = px0 + pw * (hi / (n_h - 1))
            lines.append(f'  <text x="{hx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono, Consolas, monospace" font-size="9.0" font-weight="600" fill="#475569">{_esc(hitem["label"])}</text>')

    # Plot each layer line
    for layer in layers:
        lid = layer["id"]
        col = layer["color"]
        pts = []
        for hi, hitem in enumerate(history):
            val = float(hitem["scores"][lid])
            hx = px0 + pw * (hi / (n_h - 1))
            hy = py1 - ph * ((val - 20.0) / 80.0)
            pts.append((hx, hy))
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" points="{pstr}"/>')
        for hx, hy in pts:
            lines.append(f'  <circle cx="{hx:.1f}" cy="{hy:.1f}" r="3.2" fill="#ffffff" stroke="{col}" stroke-width="2"/>')

    # Legend inside trajectory card
    leg_items = [("L1 Geom", "#2563eb"), ("L2 Ctrl", "#059669"), ("L3 Circ", "#7c3aed"), ("L4 Dyn", "#d97706"), ("L5 Reas", "#0891b2")]
    for li, (lbl, col) in enumerate(leg_items):
        lx = rx + 14 + li * 66
        ly = ty + th - 14
        lines.append(f'  <rect x="{lx}" y="{ly - 7}" width="8" height="8" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 11}" y="{ly}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="9.5" font-weight="600" fill="#334155">{lbl}</text>')

    # Right column BOTTOM: Epistemic Scoring Rubric (x=788..1134, y=384..594)
    ry = 384
    rh = 210
    lines.extend(
        [
            f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2" filter="url(#cardShadow)"/>',
            f'  <text x="{rx + 16}" y="{ry + 24}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="13" font-weight="800" fill="#0f172a">Epistemic Scoring Rubric</text>',
            f'  <text x="{rx + 16}" y="{ry + 40}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" fill="#64748b">How each band is earned (no vibes, receipts only)</text>',
        ]
    )
    band_colors = ["#64748b", "#0891b2", "#7c3aed", "#059669", "#0f172a"]
    for ri, rub in enumerate(doc["rubric"]):
        row_y = ry + 61 + ri * 29
        bc = band_colors[ri % len(band_colors)]
        crit_s = _truncate(rub.get("short_criteria") or rub["criteria"], 40)
        lines.extend(
            [
                f'  <rect x="{rx + 14}" y="{row_y - 12}" width="54" height="20" rx="4" fill="{bc}"/>',
                f'  <text x="{rx + 41}" y="{row_y + 1.5}" text-anchor="middle" font-family="JetBrains Mono, Consolas, monospace" font-size="9.5" font-weight="700" fill="#ffffff">{_esc(rub["band"])}</text>',
                f'  <text x="{rx + 76}" y="{row_y - 2}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10" font-weight="700" fill="#0f172a">{_esc(rub["label"])}</text>',
                f'  <text x="{rx + 76}" y="{row_y + 10}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="9.2" fill="#64748b">{_esc(crit_s)}</text>',
            ]
        )

    # Footer bar
    lines.append(f'  <text x="28" y="{H - 8}" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="10.5" fill="#64748b">Auto-generated from data/ai_understanding_progress.json · White tick inside each bar = previous version · Dashed track = unresolved scientific frontier</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_html(doc: dict[str, Any]) -> str:
    payload = json.dumps(doc, indent=2)
    ver = _esc(doc["current_version"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CORTEX — Map of Current AI Understanding ({ver})</title>
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #111827;
      --card: #1e293b;
      --border: #334155;
      --fg: #f8fafc;
      --muted: #94a3b8;
      --success: #34d399;
      --warning: #fbbf24;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1020px; margin: 0 auto; padding: 28px 20px 56px; }}
    .top {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .nav a {{
      color: var(--accent); text-decoration: none; font-size: 0.88rem; font-weight: 600;
      margin-left: 14px;
    }}
    .nav a:hover {{ text-decoration: underline; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
    .btn {{
      background: var(--panel); color: var(--muted); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; font-weight: 600;
    }}
    .btn.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
    .layer {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 14px 16px; margin-bottom: 12px; cursor: pointer; transition: border-color 0.15s;
    }}
    .layer:hover {{ border-color: #64748b; }}
    .row-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }}
    .row-title {{ font-weight: 700; font-size: 1rem; }}
    .row-meta {{ display: flex; align-items: center; gap: 10px; font-size: 0.88rem; }}
    .badge {{
      padding: 2px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
      background: rgba(52, 211, 153, 0.12); color: var(--success); border: 1px solid rgba(52, 211, 153, 0.3);
    }}
    .badge.warning {{
      background: rgba(251, 191, 36, 0.12); color: var(--warning); border-color: rgba(251, 191, 36, 0.35);
    }}
    .pct {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 800; }}
    .delta {{ color: var(--success); font-weight: 600; }}
    .track {{
      width: 100%; height: 12px; border-radius: 999px; overflow: hidden;
      border: 1px dashed var(--border); background: #0f172a;
    }}
    .fill {{ height: 100%; border-radius: 999px; transition: width 0.3s ease; }}
    .detail {{
      margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border);
      font-size: 0.88rem; color: #cbd5e1; display: grid; gap: 6px;
    }}
    .detail strong {{ color: var(--fg); }}
    .receipts {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.78rem; color: var(--accent); }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; margin-top: 22px; }}
    .box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
    .box h2 {{ margin: 0 0 10px; font-size: 1rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
    th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #1e293b; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1>CORTEX Internal Engineering Milestone Rubric <span class="mono" style="color:var(--accent)">({ver})</span></h1>
        <div class="sub">Self-tracked project milestone rubric · Click any layer to inspect SHA-256 receipts, honest HOLDs &amp; unresolved seams.</div>
      </div>
      <div class="nav">
        <a href="./index.html">Open Letter</a>
        <a href="./why-networks-forget.html">Paper I</a>
        <a href="./what-models-know-vs-say.html">Paper II</a>
        <a href="./modular-geometric-brain.html">Paper III</a>
        <a href="./living-modular-brain.html">Paper IV</a>
        <a href="./modular-anatomical-ai.html">Paper V</a>
        <a href="./self-growing-modular-intelligence.html">Paper VI</a>
        <a href="./beyond-chain-of-thought-external-bbh.html">Paper VII</a>
        <a href="./full-bbh27-blind-modular-brain.html">Paper VIII</a>
        <a href="./neural-cpu-algebraic-coprocessor.html">Paper IX</a>
        <a href="./deepseek-v41-official-xray.html">DS-V4.1 Official</a>
        <a href="./blackfrost-deepseek-v41-review.html">Blackfrost Audit</a>
        <a href="./0xsero-deepseek-v41-review.html">0xSero Audit</a>
        <a href="./obliteratus-kimi-k31-review.html">Kimi 2.8T Audit</a>
        <a href="https://github.com/jacksonjp0311-gif/cortex-artificial-cognition">GitHub</a>
      </div>
    </div>

    <div class="controls">
      <button class="btn active" data-mode="all">Overview (Click to Expand)</button>
      <button class="btn" data-mode="holds">Show All Verified Holds</button>
      <button class="btn" data-mode="gaps">Show All Open Seams</button>
    </div>

    <div id="layers"></div>

    <div class="grid2">
      <div class="box">
        <h2>Version-by-Version History</h2>
        <table id="hist-table"></table>
      </div>
      <div class="box">
        <h2>Epistemic Scoring Rubric</h2>
        <table id="rubric-table"></table>
      </div>
    </div>
  </div>

  <script>
    const DATA = {payload};
    let mode = "all";
    let expandedId = DATA.layers[0]?.id || null;

    function render() {{
      const root = document.getElementById("layers");
      root.innerHTML = DATA.layers.map((l) => {{
        const delta = l.pct - l.prev;
        const open = expandedId === l.id;
        let det = "";
        if (mode === "holds") {{
          det = `<div class="detail"><div><strong>Verified:</strong> ${{l.holds}}</div><div class="receipts">Receipts: ${{l.receipts.join(" · ")}}</div></div>`;
        }} else if (mode === "gaps") {{
          det = `<div class="detail"><div><strong>Open Seam:</strong> ${{l.gaps}}</div></div>`;
        }} else if (open) {{
          det = `<div class="detail"><div><strong>Verified:</strong> ${{l.holds}}</div><div><strong>Open Seam:</strong> ${{l.gaps}}</div><div class="receipts">Receipts: ${{l.receipts.join(" · ")}}</div></div>`;
        }}
        return `
          <div class="layer" data-id="${{l.id}}">
            <div class="row-head">
              <span class="row-title">${{l.name}}</span>
              <div class="row-meta">
                <span class="badge ${{l.tone === "warning" ? "warning" : ""}}">${{l.status}}</span>
                <span class="pct">${{l.pct}}% <span class="delta">(+${{delta}}%)</span></span>
              </div>
            </div>
            <div class="track"><div class="fill" style="width:${{l.pct}}%;background:${{l.color}}"></div></div>
            ${{det}}
          </div>
        `;
      }}).join("");

      root.querySelectorAll(".layer").forEach((el) => {{
        el.addEventListener("click", () => {{
          expandedId = expandedId === el.dataset.id ? null : el.dataset.id;
          render();
        }});
      }});
    }}

    document.querySelectorAll(".btn").forEach((b) => {{
      b.addEventListener("click", () => {{
        mode = b.dataset.mode;
        document.querySelectorAll(".btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === mode));
        render();
      }});
    }});

    document.getElementById("hist-table").innerHTML =
      "<tr><th>Ver</th><th>L1</th><th>L2</th><th>L3</th><th>L4</th><th>L5</th><th>Avg</th></tr>" +
      DATA.history.map((h) => {{
        const s = h.scores;
        const avg = ((s.geom + s.control + s.circuits + s.dynamics + s.reasoning) / 5).toFixed(1);
        return `<tr><td class="mono"><strong>${{h.version}}</strong></td><td class="mono">${{s.geom}}%</td><td class="mono">${{s.control}}%</td><td class="mono">${{s.circuits}}%</td><td class="mono">${{s.dynamics}}%</td><td class="mono">${{s.reasoning}}%</td><td class="mono"><strong>${{avg}}%</strong></td></tr>`;
      }}).join("");

    document.getElementById("rubric-table").innerHTML =
      "<tr><th>Band</th><th>Stage</th><th>Criteria</th></tr>" +
      DATA.rubric.map((r) => `<tr><td class="mono"><strong>${{r.band}}</strong></td><td>${{r.label}}</td><td style="color:var(--muted)">${{r.criteria}}</td></tr>`).join("");

    render();
  </script>
</body>
</html>
"""


def main() -> int:
    doc = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text(render_svg(doc), encoding="utf-8")
    HTML_OUT.write_text(render_html(doc), encoding="utf-8")
    print(f"[OK] Generated {SVG_OUT} ({SVG_OUT.stat().st_size:,} B) and {HTML_OUT} ({HTML_OUT.stat().st_size:,} B) for {doc['current_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
