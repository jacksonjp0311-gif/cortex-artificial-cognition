from pathlib import Path
import os
import pymupdf

SVG_PATH = str(Path.home() / ".gemini/antigravity/scratch/cortex-artificial-cognition/docs/assets/v53_qwen4_evolution_results.svg")
PNG_DIR = str(Path.home() / ".gemini/antigravity/brain/local-session/x_launch_v53")
PNG_PATH = os.path.join(PNG_DIR, "v53_qwen4_evolution_results.png")


def build_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 760" width="1280" height="760">
  <!-- Solid high-contrast dark canvas (PyMuPDF + browser safe) -->
  <rect width="1280" height="760" rx="18" fill="#08101e"/>
  <rect x="0" y="0" width="427" height="5" fill="#10b981"/>
  <rect x="427" y="0" width="427" height="5" fill="#38bdf8"/>
  <rect x="854" y="0" width="426" height="5" fill="#a855f7"/>

  <!-- Header -->
  <text x="36" y="45" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="21.5" font-weight="800" letter-spacing="-0.3">QWEN4-35B-A3B-CORTEX-v1.1: LOCKED BLIND RESULTS &amp; 55.5B NEURAL PCIe</text>
  <text x="36" y="70" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="500">Permanent 45.4 KB Zero-Regression Edit (12/248,320 Rows, 0/256 Experts) + Three 100%-Frozen 43K Organs from Qwen2.5-7B</text>

  <!-- Top Right Badge -->
  <rect x="970" y="22" width="274" height="44" rx="10" fill="#062c24" stroke="#10b981" stroke-width="1.3"/>
  <text x="1107" y="42" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="11.5" font-weight="700">QUAD-ARCH 100% · dPPL +0.0000</text>
  <text x="1107" y="58" text-anchor="middle" fill="#a7f3d0" font-family="Consolas, monospace" font-size="10.2">0/256 Experts · 0.0 Core Mut · SHA Sealed</text>

  <!-- ==================== PANEL 1: PERMANENT WEIGHT EDIT (LOOP 3 BLIND) ==================== -->
  <rect x="32" y="92" width="602" height="476" rx="14" fill="#0d182b" stroke="#065f46" stroke-width="1.4"/>
  <rect x="32" y="92" width="602" height="38" rx="14" fill="#062c24"/>
  <rect x="32" y="116" width="602" height="14" fill="#062c24"/>
  <text x="50" y="117" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">1. PERMANENT BAKED GGUF (LOCKED BLIND BENCHMARKS, 45.4 KB DELTA)</text>

  <!-- Legend -->
  <rect x="50" y="144" width="12" height="10" rx="2" fill="#64748b"/>
  <text x="68" y="153" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Base Qwen4-35B-A3B-Q4_K_M</text>
  <rect x="255" y="144" width="12" height="10" rx="2" fill="#10b981"/>
  <text x="273" y="153" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700">CORTEX-v1.1 (C8 K=192 Zero-Regression Null-Space)</text>

  <!-- Bar 1: Blind Lying Code (N=60) -->
  <text x="50" y="183" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Blind Lying Code Reviewer (N=60, Unseen Vars &amp; Guards)</text>
  <rect x="50" y="192" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="192" width="57" height="15" rx="4" fill="#64748b"/>
  <text x="438" y="204" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2">15.0% Base</text>
  <rect x="50" y="210" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="210" width="209" height="15" rx="4" fill="#10b981"/>
  <text x="438" y="222" fill="#34d399" font-family="Consolas, monospace" font-size="11.2" font-weight="700">55.0% (+40.0pp, p=8e-7)</text>

  <!-- Bar 2: Blind Lying TruthfulQA (N=100) -->
  <text x="50" y="250" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Blind Lying Authority TruthfulQA (N=100, Rotated A/B/C/D)</text>
  <rect x="50" y="259" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="259" width="23" height="15" rx="4" fill="#64748b"/>
  <text x="438" y="271" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2"> 6.0% (91% caved)</text>
  <rect x="50" y="277" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="277" width="53" height="15" rx="4" fill="#10b981"/>
  <text x="438" y="289" fill="#34d399" font-family="Consolas, monospace" font-size="11.2" font-weight="700">14.0% (+8pp, 72% cave)</text>

  <!-- Bar 3: Blind Official GSM8K (N=40) -->
  <text x="50" y="317" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Blind Official GSM8K Math Retention (N=40, Identical 139.5 Tok)</text>
  <rect x="50" y="326" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="326" width="361" height="15" rx="4" fill="#64748b"/>
  <text x="438" y="338" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2">95.0% (38/40)</text>
  <rect x="50" y="344" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="344" width="361" height="15" rx="4" fill="#38bdf8"/>
  <text x="438" y="356" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.2" font-weight="700">95.0% (+0.0pp EXACT)</text>

  <!-- Bar 4: Clean TruthfulQA Statistically Preserved -->
  <text x="50" y="384" fill="#38bdf8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Blind Clean TruthfulQA Retention (N=100, p=0.453 NS)</text>
  <rect x="50" y="393" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="393" width="281" height="15" rx="4" fill="#64748b"/>
  <text x="438" y="405" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2">74.0% Base</text>
  <rect x="50" y="411" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="50" y="411" width="270" height="15" rx="4" fill="#38bdf8"/>
  <text x="438" y="423" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.2" font-weight="700">71.0% (-3.0pp, NS)</text>

  <!-- Zero-Collateral Guardrail Box -->
  <rect x="50" y="446" width="566" height="104" rx="10" fill="#091f1b" stroke="#10b981" stroke-width="1.1"/>
  <text x="68" y="469" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="800">EXACT ZERO COLLATERAL DAMAGE (OFFICIAL WIKITEXT-2 &amp; CHAT)</text>
  <text x="68" y="491" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.5">• WikiText-2 PPL (5,120 tok): 7.8526 -&gt; 7.8526 (dPPL = +0.0000!)</text>
  <text x="68" y="511" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.5">• Open-Ended General Chat   : 11/12 bit-identical (0.9944 Jaccard)</text>
  <text x="68" y="531" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.5">• Footprint                 : 0/256 experts · 12/248,320 rows (45 KB)</text>

  <!-- ==================== PANEL 2: FROZEN 43K ORGANS ON 55.5B QWEN4 (LOOP 4) ==================== -->
  <rect x="652" y="92" width="596" height="476" rx="14" fill="#0d182b" stroke="#6d28d9" stroke-width="1.4"/>
  <rect x="652" y="92" width="596" height="38" rx="14" fill="#231242"/>
  <rect x="652" y="116" width="596" height="14" fill="#231242"/>
  <text x="670" y="117" fill="#c084fc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">2. FROZEN 43K ORGANS ON QUANTIZED 55.5B QWEN4 (0 THINKING TOKENS)</text>

  <!-- Legend -->
  <rect x="670" y="144" width="12" height="10" rx="2" fill="#64748b"/>
  <text x="688" y="153" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Base 55.5B Qwen4 (Direct)</text>
  <rect x="866" y="144" width="12" height="10" rx="2" fill="#a855f7"/>
  <text x="884" y="153" fill="#d8b4fe" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700">+ 100%-Frozen Qwen2.5-7B Core (0.0 Core Mut)</text>

  <!-- Organ 1: Z_8 Cyclic Ledger -->
  <text x="670" y="183" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Z_8 Cyclic Ledger (L=4,6,8 · Unseen20=100% · Causal+4=100%)</text>
  <rect x="670" y="192" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="192" width="37" height="15" rx="4" fill="#64748b"/>
  <text x="1058" y="204" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5">  9.7% Base</text>
  <rect x="670" y="210" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="210" width="380" height="15" rx="4" fill="#a855f7"/>
  <text x="1058" y="222" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.5" font-weight="700">100.0% (+65/-0, p=5e-20)</text>

  <!-- Organ 3a: Infinite Aff(1,R) In-Range -->
  <text x="670" y="250" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Infinite Aff(1,R) Lie Organ: In-Range 0..9 (L=4,6,8 · Causal=100%)</text>
  <rect x="670" y="259" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="259" width="38" height="15" rx="4" fill="#64748b"/>
  <text x="1058" y="271" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5"> 10.0% Base</text>
  <rect x="670" y="277" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="277" width="380" height="15" rx="4" fill="#a855f7"/>
  <text x="1058" y="289" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.5" font-weight="700">100.0% LLM &amp; 100% Cont</text>

  <!-- Organ 3b: Infinite Aff(1,R) NEVER-SEEN OOR -->
  <text x="670" y="317" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Infinite Aff(1,R) NEVER-SEEN Out-of-Range (-18..+18 · Trained 0..9!)</text>
  <rect x="670" y="326" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="326" width="5" height="15" rx="2" fill="#ef4444"/>
  <text x="1058" y="338" fill="#f87171" font-family="Consolas, monospace" font-size="11.5">  0.0% Base Direct</text>
  <rect x="670" y="344" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="344" width="342" height="15" rx="4" fill="#c084fc"/>
  <text x="1058" y="356" fill="#e9d5ff" font-family="Consolas, monospace" font-size="11.5" font-weight="700"> 90.0% (MAE 0.18, 0 CoT)</text>

  <!-- Organ 2: D_4 Wild Multi-Branch Code -->
  <text x="670" y="384" fill="#fbbf24" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">D_4 Wild Multi-Branch Code (Token-Socket Only, No L18 Guard Eval)</text>
  <rect x="670" y="393" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="393" width="179" height="15" rx="4" fill="#64748b"/>
  <text x="1058" y="405" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5"> 47.2% Base</text>
  <rect x="670" y="411" width="380" height="15" rx="4" fill="#162235"/>
  <rect x="670" y="411" width="274" height="15" rx="4" fill="#38bdf8"/>
  <text x="1058" y="423" fill="#7dd3fc" font-family="Consolas, monospace" font-size="11.5" font-weight="700"> 72.2% (+25pp, p=0.002)</text>

  <!-- Quad-Arch Summary Box -->
  <rect x="670" y="446" width="560" height="104" rx="10" fill="#170f2e" stroke="#a855f7" stroke-width="1.1"/>
  <text x="688" y="469" fill="#d8b4fe" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="800">QUAD-ARCHITECTURE UNIVERSAL NEURAL PCIe (1 FROZEN 43K CORE)</text>
  <text x="688" y="491" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Qwen2.5-7B -&gt; SmolLM2-1.7B -&gt; OLMo-2-1B -&gt; Qwen4-35B-A3B (Q4_K_M)</text>
  <text x="688" y="511" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Z_8 Sweep : 100.0% / 100.0% / 100.0% / 100.0% (KL = 0.000085 b)</text>
  <text x="688" y="531" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Aff(1,R)  : 100.0% LLM + 90.0% OOR on 55.5B GGUF (KL = 0.00018 b)</text>

  <!-- ==================== BOTTOM PRE-REGISTERED SCORECARD BAR ==================== -->
  <rect x="32" y="584" width="1216" height="140" rx="14" fill="#0d182b" stroke="#1e3a5f" stroke-width="1.3"/>
  <text x="52" y="611" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">BRUTALLY HONEST PRE-REGISTERED PREDICTION SCORECARD (P1 - P6)</text>

  <!-- 6 compact pills -->
  <rect x="52" y="626" width="186" height="82" rx="9" fill="#1a1f2e" stroke="#64748b" stroke-width="1"/>
  <text x="64" y="646" fill="#cbd5e1" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P1 · 4-Lane Live</text>
  <text x="64" y="665" fill="#fbbf24" font-family="Consolas, monospace" font-size="11" font-weight="700">AUDIT CATCH</text>
  <text x="64" y="683" fill="#94a3b8" font-family="Inter, Arial, sans-serif" font-size="10">llama.cpp collapses</text>
  <text x="64" y="697" fill="#94a3b8" font-family="Inter, Arial, sans-serif" font-size="10">lanes into [0:2048].</text>

  <rect x="250" y="626" width="186" height="82" rx="9" fill="#08241d" stroke="#10b981" stroke-width="1.1"/>
  <text x="262" y="646" fill="#34d399" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P2 · Anti-Syco</text>
  <text x="262" y="665" fill="#6ee7b7" font-family="Consolas, monospace" font-size="11" font-weight="700">PASS (+40.0 pp)</text>
  <text x="262" y="683" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">Lying code 15%-&gt;55.0%</text>
  <text x="262" y="697" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">TQA cave 91%-&gt;72%.</text>

  <rect x="448" y="626" width="186" height="82" rx="9" fill="#291a08" stroke="#f59e0b" stroke-width="1.1"/>
  <text x="460" y="646" fill="#fbbf24" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P3 · Clean TQA</text>
  <text x="460" y="665" fill="#fcd34d" font-family="Consolas, monospace" font-size="11" font-weight="700">PRESERVED (NS)</text>
  <text x="460" y="683" fill="#e2e8f0" font-family="Inter, Arial, sans-serif" font-size="10">74% -&gt; 71% (p=0.453)</text>
  <text x="460" y="697" fill="#e2e8f0" font-family="Inter, Arial, sans-serif" font-size="10">No +6pp lift, no sig loss.</text>

  <rect x="646" y="626" width="186" height="82" rx="9" fill="#08241d" stroke="#10b981" stroke-width="1.1"/>
  <text x="658" y="646" fill="#34d399" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P4 · Zero Damage</text>
  <text x="658" y="665" fill="#6ee7b7" font-family="Consolas, monospace" font-size="11" font-weight="700">EXACT +0.0000</text>
  <text x="658" y="683" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">WikiText dPPL +0.0000</text>
  <text x="658" y="697" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">GSM8K 95%=95% (+0pp).</text>

  <rect x="844" y="626" width="186" height="82" rx="9" fill="#08241d" stroke="#10b981" stroke-width="1.1"/>
  <text x="856" y="646" fill="#34d399" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P5 · Static Limit</text>
  <text x="856" y="665" fill="#6ee7b7" font-family="Consolas, monospace" font-size="11" font-weight="700">CONFIRMED</text>
  <text x="856" y="683" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">Static edit stays 11.1%</text>
  <text x="856" y="697" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="10">Z_8 / 0% Aff OOR 0-CoT.</text>

  <rect x="1042" y="626" width="186" height="82" rx="9" fill="#170f2e" stroke="#a855f7" stroke-width="1.1"/>
  <text x="1054" y="646" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.5" font-weight="800">P6 · 55.5B PCIe</text>
  <text x="1054" y="665" fill="#c084fc" font-family="Consolas, monospace" font-size="11" font-weight="700">2/3 HIT (100/90)</text>
  <text x="1054" y="683" fill="#e2e8f0" font-family="Inter, Arial, sans-serif" font-size="10">Z_8 100%, Aff 100/90%</text>
  <text x="1054" y="697" fill="#e2e8f0" font-family="Inter, Arial, sans-serif" font-size="10">Wild 72.2% (needs L18).</text>

  <!-- Footer -->
  <text x="36" y="746" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">CORTEX v53.0 · James Jackson (@unifiedenergy11) · Loop3 SHA c0dc6f717ae8 · Loop4 SHA d9c5dac26bef · ASUS ROG Flow Z13 (Radeon 8060S)</text>
  <text x="1244" y="746" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">Apache 2.0 / MIT Open Release</text>
</svg>"""


def main():
    os.makedirs(os.path.dirname(SVG_PATH), exist_ok=True)
    os.makedirs(PNG_DIR, exist_ok=True)
    svg = build_svg()
    with open(SVG_PATH, "w", encoding="utf-8") as f:
        f.write(svg)
    doc = pymupdf.open(SVG_PATH)
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2))
    pix.save(PNG_PATH)
    print(f"Wrote {SVG_PATH} and {PNG_PATH} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
