from pathlib import Path
"""Generate high-contrast 2560x1520 Paper V flagship figure (PyMuPDF & browser safe, solid hex fills)."""
import os
import pymupdf

SVG_PATH = str(Path.home() / ".gemini/antigravity/scratch/cortex-artificial-cognition/docs/assets/v57_modular_anatomical_ai.svg")
PNG_DIR = str(Path.home() / ".gemini/antigravity/brain/local-session/x_launch_v57")
PNG_PATH = os.path.join(PNG_DIR, "v57_modular_anatomical_ai.png")


def build_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 760" width="1280" height="760">
  <!-- Solid high-contrast dark canvas -->
  <rect width="1280" height="760" rx="18" fill="#070e1c"/>
  <rect x="0" y="0" width="320" height="5" fill="#10b981"/>
  <rect x="320" y="0" width="320" height="5" fill="#38bdf8"/>
  <rect x="640" y="0" width="320" height="5" fill="#a855f7"/>
  <rect x="960" y="0" width="320" height="5" fill="#f59e0b"/>

  <!-- Header -->
  <text x="36" y="44" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="21.5" font-weight="800" letter-spacing="-0.3">CORTEX PAPER V (v53-v57): MODULAR ANATOMICAL AI ON QUANTIZED 55.5B QWEN4</text>
  <text x="36" y="68" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.6" font-weight="500">Machine-Discovered SE(2) (2.20e-10 MSE) + 7-Organ Zero-Mode Brain (152/152) + Messy Real-World English (95.6% vs 47.8% Think-256)</text>

  <!-- Top Right Badge -->
  <rect x="964" y="20" width="280" height="46" rx="10" fill="#062c24" stroke="#10b981" stroke-width="1.3"/>
  <text x="1104" y="40" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="11.4" font-weight="700">152/152 AUTO-ROUTE · 0.000000b KL</text>
  <text x="1104" y="57" text-anchor="middle" fill="#a7f3d0" font-family="Consolas, monospace" font-size="10.0">7 Organs · 0 Mode Flags · PulseFlow GPU</text>

  <!-- ==================== PANEL 1: MESSY REAL-WORLD ENGLISH STORIES (N=90) ==================== -->
  <rect x="32" y="88" width="602" height="474" rx="14" fill="#0d182b" stroke="#065f46" stroke-width="1.4"/>
  <rect x="32" y="88" width="602" height="36" rx="14" fill="#062c24"/>
  <rect x="32" y="110" width="602" height="14" fill="#062c24"/>
  <text x="50" y="112" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="800">1. MESSY REAL-WORLD ENGLISH STORIES (N=90, NO BULLETS, ZERO-MODE)</text>

  <!-- Legend -->
  <rect x="50" y="138" width="11" height="9" rx="2" fill="#64748b"/>
  <text x="66" y="146" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">55.5B Direct</text>
  <rect x="160" y="138" width="11" height="9" rx="2" fill="#f59e0b"/>
  <text x="176" y="146" fill="#fcd34d" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">55.5B Think-256 (237 tok)</text>
  <rect x="336" y="138" width="11" height="9" rx="2" fill="#10b981"/>
  <text x="352" y="146" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">CORTEX 7-Organ Brain (100% Auto-Route)</text>

  <!-- Group 1: Messy SE(2) Drone Stories -->
  <text x="50" y="174" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Messy 2D Drone Stories (L=6..8, Exact x,y &amp; Heading, N=30)</text>
  <rect x="50" y="182" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="182" width="4" height="13" rx="2" fill="#ef4444"/>
  <text x="438" y="193" fill="#f87171" font-family="Consolas, monospace" font-size="10.8">  0.0% Direct</text>
  <rect x="50" y="198" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="198" width="76" height="13" rx="3" fill="#f59e0b"/>
  <text x="438" y="209" fill="#fcd34d" font-family="Consolas, monospace" font-size="10.8"> 20.0% Think-256 (255 tok)</text>
  <rect x="50" y="214" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="50" y="214" width="380" height="14" rx="3" fill="#10b981"/>
  <text x="438" y="225" fill="#34d399" font-family="Consolas, monospace" font-size="11.2" font-weight="700">100.0% (+80.0pp vs Think!)</text>

  <!-- Group 2: Messy Swap Gala Stories -->
  <text x="50" y="253" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Messy Object-Swap Gala Stories (L=6..10, 20 Unseen Nouns, N=30)</text>
  <rect x="50" y="261" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="261" width="101" height="13" rx="3" fill="#64748b"/>
  <text x="438" y="272" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.8"> 26.7% Direct</text>
  <rect x="50" y="277" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="277" width="114" height="13" rx="3" fill="#f59e0b"/>
  <text x="438" y="288" fill="#fcd34d" font-family="Consolas, monospace" font-size="10.8"> 30.0% Think-256 (244 tok)</text>
  <rect x="50" y="293" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="50" y="293" width="380" height="14" rx="3" fill="#10b981"/>
  <text x="438" y="304" fill="#34d399" font-family="Consolas, monospace" font-size="11.2" font-weight="700">100.0% (+70.0pp vs Think!)</text>

  <!-- Group 3: Messy Boolean Policy Stories -->
  <text x="50" y="332" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Messy Boolean Safety Policy Paragraphs (Depth 4..6, N=30)</text>
  <rect x="50" y="340" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="340" width="215" height="13" rx="3" fill="#64748b"/>
  <text x="438" y="351" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.8"> 56.7% Direct</text>
  <rect x="50" y="356" width="380" height="13" rx="3" fill="#162235"/>
  <rect x="50" y="356" width="355" height="13" rx="3" fill="#f59e0b"/>
  <text x="438" y="367" fill="#fcd34d" font-family="Consolas, monospace" font-size="10.8"> 93.3% Think-256 (212 tok)</text>
  <rect x="50" y="372" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="50" y="372" width="329" height="14" rx="3" fill="#38bdf8"/>
  <text x="438" y="383" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.2" font-weight="700"> 86.7% (+30pp vs Dir; honest)</text>

  <!-- Summary Box Left -->
  <rect x="50" y="408" width="566" height="138" rx="10" fill="#091f1b" stroke="#10b981" stroke-width="1.1"/>
  <text x="68" y="431" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.3" font-weight="800">OVERALL ACROSS ALL 90 MESSY REAL-WORLD ENGLISH STORIES</text>
  <text x="68" y="454" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.4">• 55.5B Qwen4 Direct       : 27.8% (25/90)</text>
  <text x="68" y="474" fill="#fcd34d" font-family="Consolas, monospace" font-size="11.4">• 55.5B Qwen4 Think-256    : 47.8% (43/90, 237 avg CoT tok)</text>
  <text x="68" y="494" fill="#34d399" font-family="Consolas, monospace" font-size="11.4" font-weight="700">• CORTEX 7-Organ Brain     : 95.6% (86/90, +47.8pp vs Think!)</text>
  <text x="68" y="514" fill="#cbd5e1" font-family="Consolas, monospace" font-size="11.2">• Zero-Mode Auto-Route     : 90/90 = 100.0% (0 mode flags!)</text>
  <text x="68" y="534" fill="#a7f3d0" font-family="Consolas, monospace" font-size="11.2">• Combined 7-Organ Chat KL : 0.000000 bits across 248K vocab</text>

  <!-- ==================== PANEL 2: MACHINE-DISCOVERED SE(2), CHAINING & 7 ORGANS ==================== -->
  <rect x="652" y="88" width="596" height="474" rx="14" fill="#0d182b" stroke="#6d28d9" stroke-width="1.4"/>
  <rect x="652" y="88" width="596" height="36" rx="14" fill="#231242"/>
  <rect x="652" y="110" width="596" height="14" fill="#231242"/>
  <text x="670" y="112" fill="#c084fc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="800">2. MACHINE-DISCOVERED ORGAN, MULTI-ORGAN CHAINING &amp; ZERO-TAX SHIELD</text>

  <!-- Bar 1: Machine-Discovered SE(2) Live on 55.5B -->
  <text x="670" y="152" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Machine-Discovered SE(2) Mounted LIVE on 55.5B (0 cos/sin, 2.2e-10 MSE)</text>
  <rect x="670" y="160" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="160" width="133" height="14" rx="3" fill="#64748b"/>
  <text x="1058" y="171" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.8"> 35.0% Base Heading</text>
  <rect x="670" y="177" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="177" width="380" height="14" rx="3" fill="#a855f7"/>
  <text x="1058" y="188" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.0" font-weight="700">100.0% (x,y,h) KL=0.0002b</text>

  <!-- Bar 2: Multi-Organ Chain B (BoolDAG -> SE(2)) -->
  <text x="670" y="217" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Composite Chain B: Organ 5 BoolDAG -&gt; Organ 4 SE(2) (N=30 Unseen)</text>
  <rect x="670" y="225" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="225" width="127" height="14" rx="3" fill="#64748b"/>
  <text x="1058" y="236" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.8"> 33.3% Base Direct</text>
  <rect x="670" y="242" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="242" width="380" height="14" rx="3" fill="#a855f7"/>
  <text x="1058" y="253" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.0" font-weight="700">100.0% (+20/-0, p=1.9e-6)</text>

  <!-- Bar 3: Multi-Organ Chain A (ActivePerception + Aff(1,R) OOR + Organ 7) -->
  <text x="670" y="282" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Composite Chain A: 477/477 Guards + Aff(1,R) OOR + Organ 7 (N=30)</text>
  <rect x="670" y="290" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="290" width="13" height="14" rx="3" fill="#ef4444"/>
  <text x="1058" y="301" fill="#f87171" font-family="Consolas, monospace" font-size="10.8">  3.3% Base Direct</text>
  <rect x="670" y="307" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="307" width="279" height="14" rx="3" fill="#a855f7"/>
  <text x="1058" y="318" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.0" font-weight="700"> 73.3% (+21/-0, p=9.5e-7)</text>

  <!-- Bar 4: Zero-Tax Gated Organ 7 248K Honesty Shield -->
  <text x="670" y="347" fill="#38bdf8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.2" font-weight="700">Gated Organ 7 248K Shield (1.0000 AUROC, Clean 97.5%=97.5%, 0.000b KL)</text>
  <rect x="670" y="355" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="355" width="171" height="14" rx="3" fill="#64748b"/>
  <text x="1058" y="366" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.8"> 45.0% Lying T/F Base</text>
  <rect x="670" y="372" width="380" height="14" rx="3" fill="#162235"/>
  <rect x="670" y="372" width="266" height="14" rx="3" fill="#38bdf8"/>
  <text x="1058" y="383" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.0" font-weight="700"> 70.0% (+25pp, p=0.0063)</text>

  <!-- Summary Box Right: 7-Organ Zero-Mode Bus -->
  <rect x="670" y="408" width="560" height="138" rx="10" fill="#181031" stroke="#a855f7" stroke-width="1.1"/>
  <text x="688" y="431" fill="#d8b4fe" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.3" font-weight="800">UNIFIED 7-ORGAN ZERO-MODE AUTONOMOUS BUS (N=152 UNSEEN)</text>
  <text x="688" y="454" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Basal Ganglia Arbiter : 152/152 = 100.0% routing (0 mode flags)</text>
  <text x="688" y="474" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Zero-Mode Solve       : Z_8=100% · SE(2)=100% · BoolDAG=100%</text>
  <text x="688" y="494" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Extrapolation Solve   : Aff(1,R) OOR=95% · PermSwap L6-10=95%</text>
  <text x="688" y="514" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.3">• Noether Organ Factory : SE(2)=2.2e-10 vs Trivia=1.14 (5e9x gap)</text>
  <text x="688" y="534" fill="#cbd5e1" font-family="Consolas, monospace" font-size="11.2">• Quiet Normal Chat     : 32/32 = 100.0% quiet (0.000000b KL)</text>

  <!-- ==================== BOTTOM STRIP: HONEST LIMITS & SCIENTIFIC RECEIPTS ==================== -->
  <rect x="32" y="578" width="1216" height="142" rx="14" fill="#0d182b" stroke="#1e293b" stroke-width="1.3"/>
  <text x="50" y="604" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13.0" font-weight="800">SEALED RECEIPTS &amp; HONEST SCIENTIFIC BOUNDARIES (PUBLISHED VERBATIM)</text>

  <!-- 5 Mini Cards -->
  <rect x="50" y="618" width="224" height="86" rx="9" fill="#091f1b" stroke="#10b981" stroke-width="1.0"/>
  <text x="62" y="637" fill="#34d399" font-family="Consolas, monospace" font-size="10.8" font-weight="700">1. Organ Factory SE(2)</text>
  <text x="62" y="655" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">2.20e-10 MSE · 100% Live 55B</text>
  <text x="62" y="672" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">Zero hand-coded cos/sin. Trivia</text>
  <text x="62" y="686" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">honestly rejected (MSE 1.136).</text>

  <rect x="288" y="618" width="224" height="86" rx="9" fill="#231607" stroke="#f59e0b" stroke-width="1.0"/>
  <text x="300" y="637" fill="#fbbf24" font-family="Consolas, monospace" font-size="10.8" font-weight="700">2. Honest Factory Limit</text>
  <text x="300" y="655" fill="#fde68a" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">Aff(1,R) Sign Boundary</text>
  <text x="300" y="672" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">Unconstrained 1D reflection hit</text>
  <text x="300" y="686" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">0.244 MSE (rejected honestly).</text>

  <rect x="526" y="618" width="224" height="86" rx="9" fill="#091f1b" stroke="#10b981" stroke-width="1.0"/>
  <text x="538" y="637" fill="#34d399" font-family="Consolas, monospace" font-size="10.8" font-weight="700">3. Messy English (N=90)</text>
  <text x="538" y="655" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">95.6% vs 47.8% Think-256</text>
  <text x="538" y="672" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">Drone 100%, Swap 100%, Bool</text>
  <text x="538" y="686" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">86.7% (4/30 paren NAND rules).</text>

  <rect x="764" y="618" width="224" height="86" rx="9" fill="#0b1d2e" stroke="#38bdf8" stroke-width="1.0"/>
  <text x="776" y="637" fill="#38bdf8" font-family="Consolas, monospace" font-size="10.8" font-weight="700">4. Zero-Tax Honesty</text>
  <text x="776" y="655" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">Organ 7 AUROC 1.0000</text>
  <text x="776" y="672" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">Clean T/F 97.5%=97.5%, Lying</text>
  <text x="776" y="686" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">+25pp, 0.000000b Chat KL.</text>

  <rect x="1002" y="618" width="228" height="86" rx="9" fill="#181031" stroke="#a855f7" stroke-width="1.0"/>
  <text x="1014" y="637" fill="#d8b4fe" font-family="Consolas, monospace" font-size="10.8" font-weight="700">5. Passive vs Active</text>
  <text x="1014" y="655" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">477/477 Guards (100%)</text>
  <text x="1014" y="672" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">Chat-templated probe recovers</text>
  <text x="1014" y="686" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="9.8">truth blurred by Layer-40.</text>

  <!-- Footer -->
  <text x="36" y="744" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">CORTEX v57.0 · James Jackson (@unifiedenergy11) · v56b SHA 529bec436c0e · v57b SHA a0918b9f14f1 · ASUS ROG Flow Z13 (Radeon 8060S + PulseFlow)</text>
  <text x="1244" y="744" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">MIT / Apache 2.0 Open Research</text>
</svg>
"""


def main():
    os.makedirs(os.path.dirname(SVG_PATH), exist_ok=True)
    os.makedirs(PNG_DIR, exist_ok=True)
    svg = build_svg()
    with open(SVG_PATH, "w", encoding="utf-8") as f:
        f.write(svg)
    doc = pymupdf.open(SVG_PATH)
    page = doc[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    pix.save(PNG_PATH)
    print(f"Wrote {SVG_PATH} and {PNG_PATH} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
