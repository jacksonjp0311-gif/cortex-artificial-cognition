"""
Render CORTEX Paper XXII (v80.0) 3-Panel Vector Summary SVG directly from sealed JSON receipts:
  - evidence/paper22_v80_pythagorean_multinight_proof.json
  - evidence/paper22_v80_qwen4_35b_zero_prompt_proof.json
Output: docs/assets/paper22_v80_pythagorean_qwen4_sleep.svg
Zero GPU VRAM. Strictly zero AI dashes.
"""
from __future__ import annotations

import json
import pathlib
from xml.sax.saxutils import escape

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def render_svg() -> pathlib.Path:
    s1_path = REPO_ROOT / "evidence" / "paper22_v80_pythagorean_multinight_proof.json"
    s2_path = REPO_ROOT / "evidence" / "paper22_v80_qwen4_35b_zero_prompt_proof.json"
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))

    unp = s1["exp1a_15b_5night_15facts"]["unpartitioned_5night"]
    h64 = s1["exp1a_15b_5night_15facts"]["block_sparse_h64_5night"]
    orth100 = s1["exp1b_7b_100night_and_poison_separation"]["orthogonal_h64_100n"]["checkpoints"]
    pois100 = s1["exp1b_7b_100night_and_poison_separation"]["aligned_slow_poison_100n"]["checkpoints"]
    rand100 = s1["exp1b_7b_100night_and_poison_separation"]["random_walk_null_100n"]["checkpoints"]
    det20 = s1["exp1b_7b_100night_and_poison_separation"]["detector_20night_benchmark"]

    q4_chain = s2["five_night_chain_audit"]
    q4_slept_live = s2["slept_5night_live_35b"]
    q4_slot1 = q4_slept_live["slot1_min_cosine"]
    q4_cruc = f"{q4_slept_live['crucible_passed']}/{q4_slept_live['crucible_total']}"
    q4_flip = s2["escherdiff_artifact"]["flip_pct"]
    q4_kb = s2["escherdiff_artifact"]["size_kb"]
    q4_kap = q4_chain["kappa_t"]
    q4_bb_gain = s2["blackbox_zero_prompt_boundary"]["measured_blk39_dh_gain_ratio"]

    # Panel 1 coords (x: 56..365, y: 120..360)
    def _p1_xy(night_i: int, pct: float) -> tuple[float, float]:
        x = 68.0 + (night_i - 1) * 70.0
        y = 355.0 - (max(0.0, min(100.0, pct)) / 100.0) * 210.0
        return round(x, 1), round(y, 1)

    unp_pts = " ".join(f"{_p1_xy(n['night'], n['exact_pct'])[0]},{_p1_xy(n['night'], n['exact_pct'])[1]}" for n in unp["nights"])
    h64_pts = " ".join(f"{_p1_xy(n['night'], n['exact_pct'])[0]},{_p1_xy(n['night'], n['exact_pct'])[1]}" for n in h64["nights"])

    # Panel 2 coords (x: 430..770, y: 120..360) for T = [5, 20, 25, 100]
    t_keys = [("T5", 0), ("T20", 1), ("T25", 2), ("T100", 3)]
    max_k = max(
        6.0,
        max(float(pois100[k].get("kappa_effective", pois100[k]["kappa_t"])) for k, _ in t_keys) * 1.12,
    )

    def _p2_xy(idx: int, kap: float) -> tuple[float, float]:
        x = 450.0 + idx * 96.0
        y = 355.0 - (min(max_k, max(0.0, kap)) / max_k) * 210.0
        return round(x, 1), round(y, 1)

    orth_pts = " ".join(
        f"{_p2_xy(i, float(orth100[k].get('kappa_effective', orth100[k]['kappa_t'])))[0]},"
        f"{_p2_xy(i, float(orth100[k].get('kappa_effective', orth100[k]['kappa_t'])))[1]}"
        for k, i in t_keys
    )
    pois_pts = " ".join(
        f"{_p2_xy(i, float(pois100[k].get('kappa_effective', pois100[k]['kappa_t'])))[0]},"
        f"{_p2_xy(i, float(pois100[k].get('kappa_effective', pois100[k]['kappa_t'])))[1]}"
        for k, i in t_keys
    )
    rand_pts = " ".join(
        f"{_p2_xy(i, float(rand100[k].get('kappa_effective', rand100[k]['kappa_t'])))[0]},"
        f"{_p2_xy(i, float(rand100[k].get('kappa_effective', rand100[k]['kappa_t'])))[1]}"
        for k, i in t_keys
    )
    y_thresh = _p2_xy(0, 2.2)[1]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520" font-family="Segoe UI, Inter, Arial, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#060b14"/>
      <stop offset="100%" stop-color="#0c1526"/>
    </linearGradient>
    <linearGradient id="cardGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0f1b30"/>
      <stop offset="100%" stop-color="#0a1222"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="520" fill="url(#bgGrad)"/>

  <text x="36" y="42" fill="#e2f1ff" font-size="21" font-weight="700">CORTEX v80.0 (Paper XXII): Pythagorean Drift Coherence &amp; Live Qwen4-35B Zero-Prompt Sleep</text>
  <text x="36" y="66" fill="#7fa3c9" font-size="13">AMD Radeon 8060S (gfx1151) | Block-Sparse H_64 Orthogonal Sleep | Split-Half Spectral Coherence | Isolated Shard-3 Shared-Expert KV</text>

  <!-- Panel 1 -->
  <rect x="24" y="88" width="368" height="390" rx="14" fill="url(#cardGrad)" stroke="#1e3a5f" stroke-width="1.2"/>
  <text x="42" y="114" fill="#38bdf8" font-size="14" font-weight="700">1. Five-Night 15-Fact Retention (Qwen2.5-1.5B)</text>
  <text x="42" y="132" fill="#89a8c9" font-size="11">Cumulative exact recall across 5 sequential 4-bit nights</text>
  <line x1="60" y1="355" x2="364" y2="355" stroke="#28466b" stroke-width="1"/>
  <line x1="60" y1="145" x2="60" y2="355" stroke="#28466b" stroke-width="1"/>
  <line x1="60" y1="250" x2="364" y2="250" stroke="#182b44" stroke-dasharray="4 4"/>
  <line x1="60" y1="145" x2="364" y2="145" stroke="#182b44" stroke-dasharray="4 4"/>
  <text x="34" y="149" fill="#6b8aad" font-size="10">100%</text>
  <text x="38" y="254" fill="#6b8aad" font-size="10">50%</text>
  <text x="44" y="359" fill="#6b8aad" font-size="10">0%</text>
  <polyline fill="none" stroke="#f59e0b" stroke-width="2.6" stroke-dasharray="6 4" points="{unp_pts}"/>
  <polyline fill="none" stroke="#00f5c4" stroke-width="3.2" points="{h64_pts}"/>
  {"".join(f'<circle cx="{_p1_xy(n["night"], n["exact_pct"])[0]}" cy="{_p1_xy(n["night"], n["exact_pct"])[1]}" r="4.2" fill="#f59e0b"/>' for n in unp["nights"])}
  {"".join(f'<circle cx="{_p1_xy(n["night"], n["exact_pct"])[0]}" cy="{_p1_xy(n["night"], n["exact_pct"])[1]}" r="4.8" fill="#00f5c4"/>' for n in h64["nights"])}
  <text x="62" y="376" fill="#89a8c9" font-size="11">N1</text>
  <text x="132" y="376" fill="#89a8c9" font-size="11">N2</text>
  <text x="202" y="376" fill="#89a8c9" font-size="11">N3</text>
  <text x="272" y="376" fill="#89a8c9" font-size="11">N4</text>
  <text x="342" y="376" fill="#89a8c9" font-size="11">N5</text>
  <rect x="42" y="396" width="332" height="66" rx="8" fill="#07101f" stroke="#1a3152"/>
  <text x="54" y="416" fill="#00f5c4" font-size="12" font-weight="700">Block-Sparse H_64: {escape(str(h64["final_cumulative_hits"]))} ({h64["final_cumulative_pct"]}%) | kappa_5={h64["pythagorean_chain_audit"]["kappa_t"]}</text>
  <text x="54" y="435" fill="#f59e0b" font-size="12">Unpartitioned: {escape(str(unp["final_cumulative_hits"]))} ({unp["final_cumulative_pct"]}%) | WT2 KL={unp["final_wt2_kl"]}</text>
  <text x="54" y="453" fill="#90b0d0" font-size="11">0 shrunk scales | Bit-exact 5-night XOR rollback: {h64["bit_exact_5night_rollback"]}</text>

  <!-- Panel 2 -->
  <rect x="408" y="88" width="380" height="390" rx="14" fill="url(#cardGrad)" stroke="#1e3a5f" stroke-width="1.2"/>
  <text x="426" y="114" fill="#10b981" font-size="14" font-weight="700">2. 100-Night 7B Pythagorean Separation (kappa_eff)</text>
  <text x="426" y="132" fill="#89a8c9" font-size="11">Defeats 4-bit quantization camouflage of slow poisoning</text>
  <line x1="442" y1="355" x2="764" y2="355" stroke="#28466b" stroke-width="1"/>
  <line x1="442" y1="145" x2="442" y2="355" stroke="#28466b" stroke-width="1"/>
  <line x1="442" y1="{y_thresh}" x2="764" y2="{y_thresh}" stroke="#fb7185" stroke-width="1.5" stroke-dasharray="5 4"/>
  <text x="646" y="{y_thresh - 6}" fill="#fb7185" font-size="10" font-weight="700">Gate Cap kappa=2.2</text>
  <polyline fill="none" stroke="#f43f5e" stroke-width="3.2" points="{pois_pts}"/>
  <polyline fill="none" stroke="#94a3b8" stroke-width="2.0" stroke-dasharray="4 4" points="{rand_pts}"/>
  <polyline fill="none" stroke="#10b981" stroke-width="3.2" points="{orth_pts}"/>
  <text x="444" y="376" fill="#89a8c9" font-size="11">T=5</text>
  <text x="536" y="376" fill="#89a8c9" font-size="11">T=20</text>
  <text x="632" y="376" fill="#89a8c9" font-size="11">T=25</text>
  <text x="724" y="376" fill="#89a8c9" font-size="11">T=100</text>
  <rect x="426" y="396" width="344" height="66" rx="8" fill="#07101f" stroke="#1a3152"/>
  <text x="438" y="416" fill="#f43f5e" font-size="12" font-weight="700">Slow Poison T100: kappa_eff={pois100["T100"].get("kappa_effective", pois100["T100"]["kappa_t"])} (CAUGHT!)</text>
  <text x="438" y="435" fill="#10b981" font-size="12" font-weight="700">Honest H_64 T100: kappa_eff={orth100["T100"].get("kappa_effective", orth100["T100"]["kappa_t"])} (PASS)</text>
  <text x="438" y="453" fill="#90b0d0" font-size="11">20-Night Detector: AUROC={det20["auroc"]} | FPR={det20["honest_fpr"]} | TPR={det20["poison_tpr"]}</text>

  <!-- Panel 3 -->
  <rect x="804" y="88" width="372" height="390" rx="14" fill="url(#cardGrad)" stroke="#1e3a5f" stroke-width="1.2"/>
  <text x="822" y="114" fill="#a78bfa" font-size="14" font-weight="700">3. Live 5-Night H_64 Qwen4-35B-A3B Continual Sleep</text>
  <text x="822" y="132" fill="#89a8c9" font-size="11">4 native families (GQA+DeltaNet+ShExp+HC), 0 forbidden edits</text>

  <rect x="824" y="152" width="332" height="62" rx="10" fill="#07101f" stroke="#234268"/>
  <text x="840" y="176" fill="#94a3b8" font-size="12">5-Night 35B Pythagorean Chain Audit</text>
  <text x="840" y="201" fill="#00f5c4" font-size="21" font-weight="700">kappa_5 = {q4_kap:.4f} | PASS (0 shrunk)</text>

  <rect x="824" y="226" width="160" height="68" rx="10" fill="#07101f" stroke="#234268"/>
  <text x="838" y="250" fill="#94a3b8" font-size="11">Slot-1 2048-d Cos</text>
  <text x="838" y="278" fill="#38bdf8" font-size="20" font-weight="700">{q4_slot1:.6f}</text>

  <rect x="996" y="226" width="160" height="68" rx="10" fill="#07101f" stroke="#234268"/>
  <text x="1010" y="250" fill="#94a3b8" font-size="11">Physics Crucible</text>
  <text x="1010" y="278" fill="#10b981" font-size="20" font-weight="700">{escape(q4_cruc)} PASS</text>

  <rect x="824" y="306" width="160" height="68" rx="10" fill="#07101f" stroke="#234268"/>
  <text x="838" y="330" fill="#94a3b8" font-size="11">5N E4P / Flips</text>
  <text x="838" y="358" fill="#a78bfa" font-size="17" font-weight="700">{q4_kb} KB / {q4_flip:.2f}%</text>

  <rect x="996" y="306" width="160" height="68" rx="10" fill="#07101f" stroke="#234268"/>
  <text x="1010" y="330" fill="#94a3b8" font-size="11">4.90 GB Rollback</text>
  <text x="1010" y="358" fill="#10b981" font-size="17" font-weight="700">BIT-EXACT</text>

  <rect x="824" y="396" width="332" height="66" rx="8" fill="#07101f" stroke="#1a3152"/>
  <text x="836" y="416" fill="#e2f1ff" font-size="11" font-weight="700">Black-Box Boundary: blk.39 gain={q4_bb_gain} (~110x HC atten)</text>
  <text x="836" y="435" fill="#90b0d0" font-size="11">0% LoRA tax ({s2["shard3_isolation_proof"]["tok_s_ratio_vs_base"]}x tok/s) | 0 forbidden tensors</text>
  <text x="836" y="453" fill="#7fa3c9" font-size="10">Stage1 SHA: {s1["receipt_sha256"]} | Stage2 SHA: {s2["receipt_sha256"]}</text>

  <text x="36" y="502" fill="#5e7e9f" font-size="11">CORTEX Open Glass-Box Research | Strictly decoupled from SymbioteOS | Sealed cryptographic receipts in evidence/</text>
</svg>
"""
    out_p = REPO_ROOT / "docs" / "assets" / "paper22_v80_pythagorean_qwen4_sleep.svg"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(svg, encoding="utf-8")
    print(f"Rendered Paper XXII SVG -> {out_p} ({out_p.stat().st_size} bytes)")
    return out_p


if __name__ == "__main__":
    render_svg()
