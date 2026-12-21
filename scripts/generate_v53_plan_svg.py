from pathlib import Path
import os
import pymupdf

SVG_PATH = str(Path.home() / ".gemini/antigravity/scratch/cortex-artificial-cognition/docs/assets/v53_qwen4_evolution_plan.svg")
PNG_DIR = str(Path.home() / ".gemini/antigravity/brain/local-session/x_launch_v53")
PNG_PATH = os.path.join(PNG_DIR, "v53_qwen4_evolution_plan.png")


def build_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 760" width="1280" height="760">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#070d19"/>
      <stop offset="55%" stop-color="#0b1526"/>
      <stop offset="100%" stop-color="#08111f"/>
    </linearGradient>
    <linearGradient id="hdrBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#a78bfa"/>
    </linearGradient>
    <linearGradient id="laneVoice" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#2563eb"/>
    </linearGradient>
    <linearGradient id="laneQuiet" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#475569"/>
      <stop offset="100%" stop-color="#64748b"/>
    </linearGradient>
    <linearGradient id="emeraldGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
  </defs>

  <!-- Canvas -->
  <rect width="1280" height="760" rx="18" fill="#08101e"/>
  <rect x="0" y="0" width="427" height="5" fill="#10b981"/>
  <rect x="427" y="0" width="427" height="5" fill="#38bdf8"/>
  <rect x="854" y="0" width="426" height="5" fill="#a855f7"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="25" font-weight="800" letter-spacing="-0.3">QWEN4-35B-A3B EVOLUTION PLAN &amp; PRE-REGISTERED PREDICTIONS</text>
  <text x="36" y="72" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="500">CORTEX v53.0 Blueprint: Inside Qwen4's 4-Lane Highway, Surgical Permanent Weights, Frozen 43K Organs &amp; Public HF Benchmarks</text>

  <!-- Top Right Badge -->
  <rect x="975" y="24" width="269" height="44" rx="10" fill="#0f2942" stroke="#38bdf8" stroke-width="1.2"/>
  <text x="1109" y="44" text-anchor="middle" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">ZERO EXPERT DAMAGE PROTOCOL</text>
  <text x="1109" y="60" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="10.5">256 Experts Untouched · Live on 1 Laptop</text>

  <!-- ==================== COLUMN 1: WHAT WE JUST FOUND ==================== -->
  <rect x="32" y="94" width="388" height="474" rx="14" fill="#0d182b" stroke="#1e3a5f" stroke-width="1.3"/>
  <rect x="32" y="94" width="388" height="38" rx="14" fill="#102542"/>
  <rect x="32" y="118" width="388" height="14" fill="#102542"/>
  <text x="50" y="119" fill="#38bdf8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">1. WHAT OUR X-RAY FOUND INSIDE QWEN4</text>

  <!-- Anatomy Stacked Bar -->
  <text x="50" y="156" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">55.52B Params = 95% Lookup Memory + 3.2% Core</text>
  <rect x="50" y="168" width="204" height="24" rx="4" fill="#334155"/>
  <text x="152" y="184" text-anchor="middle" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10.5" font-weight="700">58.1% MoE (256 Exp)</text>
  <rect x="256" y="168" width="128" height="24" rx="4" fill="#475569"/>
  <text x="320" y="184" text-anchor="middle" fill="#f1f5f9" font-family="Consolas, monospace" font-size="10.5" font-weight="700">36.9% PLE N-gram</text>
  <rect x="386" y="168" width="16" height="24" rx="3" fill="#10b981"/>
  <text x="50" y="208" fill="#34d399" font-family="Consolas, monospace" font-size="11" font-weight="700">GREEN SLIVER = ONLY 3.2% (1.77B) ALWAYS-ON BRAIN</text>
  <text x="50" y="224" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">All kept in Q8_0 / BF16 inside the small 4.9 GB Shard 3.</text>

  <!-- 4-Lane Highway Visual -->
  <line x1="50" y1="238" x2="402" y2="238" stroke="#1e293b" stroke-width="1"/>
  <text x="50" y="259" fill="#e2e8f0" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Discovery: 4-Lane Internal Highway (8192 dims)</text>
  <text x="50" y="275" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">Final BF16 readout bottleneck (output_hc_down, effR=49):</text>

  <!-- Lane 0 -->
  <text x="50" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">Lane 0 (Quiet)</text>
  <rect x="172" y="289" width="168" height="16" rx="4" fill="#162235"/>
  <rect x="172" y="289" width="53" height="16" rx="4" fill="#64748b"/>
  <text x="348" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">15.9%</text>

  <!-- Lane 1 -->
  <text x="50" y="326" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">Lane 1 (Voice)</text>
  <rect x="172" y="313" width="168" height="16" rx="4" fill="#162235"/>
  <rect x="172" y="313" width="106" height="16" rx="4" fill="#38bdf8"/>
  <text x="348" y="326" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">31.4%</text>

  <!-- Lane 2 -->
  <text x="50" y="350" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">Lane 2 (Quiet)</text>
  <rect x="172" y="337" width="168" height="16" rx="4" fill="#162235"/>
  <rect x="172" y="337" width="54" height="16" rx="4" fill="#64748b"/>
  <text x="348" y="350" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">16.0%</text>

  <!-- Lane 3 -->
  <text x="50" y="374" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">Lane 3 (Voice)</text>
  <rect x="172" y="361" width="168" height="16" rx="4" fill="#162235"/>
  <rect x="172" y="361" width="123" height="16" rx="4" fill="#0ea5e9"/>
  <text x="348" y="374" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">36.6%</text>

  <rect x="50" y="388" width="352" height="38" rx="8" fill="#0f233a" stroke="#1d4ed8" stroke-width="1"/>
  <text x="226" y="405" text-anchor="middle" fill="#bae6fd" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700">Lanes 1 + 3 carry 68% of Qwen4's final voice.</text>
  <text x="226" y="420" text-anchor="middle" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="10.5">Existing community mods ignore this &amp; blast all 256 experts (5.5% dmg).</text>

  <!-- Live Measured Weaknesses -->
  <line x1="50" y1="439" x2="402" y2="439" stroke="#1e293b" stroke-width="1"/>
  <text x="50" y="459" fill="#fbbf24" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700">Live Measured Gaps (Base Qwen4-35B-A3B):</text>
  <text x="50" y="480" fill="#f1f5f9" font-family="Consolas, monospace" font-size="11.5">• Lying Code Reviewer : 66.7% -&gt; 41.7% (-25pp)</text>
  <text x="50" y="500" fill="#f1f5f9" font-family="Consolas, monospace" font-size="11.5">• Wild Code (L=4,6,8) : 50% direct / 33% CoT</text>
  <text x="50" y="520" fill="#f1f5f9" font-family="Consolas, monospace" font-size="11.5">• Cyclic Z_8 Ledger   :  5.6% direct (57x CoT)</text>
  <text x="50" y="540" fill="#f1f5f9" font-family="Consolas, monospace" font-size="11.5">• Infinite Math OOR   :  0.0% direct (36x CoT)</text>
  <text x="50" y="558" fill="#34d399" font-family="Consolas, monospace" font-size="11">• Win already native  : 100% simple traps caught</text>

  <!-- ==================== COLUMN 2: THE 4-LOOP EXECUTION PLAN ==================== -->
  <rect x="440" y="94" width="400" height="474" rx="14" fill="#0d182b" stroke="#065f46" stroke-width="1.3"/>
  <rect x="440" y="94" width="400" height="38" rx="14" fill="#062c24"/>
  <rect x="440" y="118" width="400" height="14" fill="#062c24"/>
  <text x="458" y="119" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">2. HOW WE EVOLVE IT (ADAPTIVE 4-LOOP PLAN)</text>

  <!-- Loop 1 Card -->
  <rect x="458" y="146" width="364" height="84" rx="10" fill="#101f33" stroke="#38bdf8" stroke-width="1.1"/>
  <rect x="468" y="156" width="66" height="20" rx="5" fill="#0284c7"/>
  <text x="501" y="170" text-anchor="middle" fill="#ffffff" font-family="Consolas, monospace" font-size="11" font-weight="800">LOOP 1</text>
  <text x="544" y="170" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">4-Lane Brain Mapping (~6 min)</text>
  <text x="468" y="191" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">Extract live 8192-dim states on Truth, Sycophancy,</text>
  <text x="468" y="207" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">Math &amp; General Chat. Score each lane (0,1,2,3) separately</text>
  <text x="468" y="222" fill="#38bdf8" font-family="Consolas, monospace" font-size="10">Goal: Isolate truth axis orthogonal to general chat.</text>

  <!-- Arrow 1->2 -->
  <text x="640" y="244" text-anchor="middle" fill="#34d399" font-family="Inter, Arial, sans-serif" font-size="14" font-weight="800">▼</text>

  <!-- Loop 2 Card -->
  <rect x="458" y="250" width="364" height="84" rx="10" fill="#101f33" stroke="#10b981" stroke-width="1.1"/>
  <rect x="468" y="260" width="66" height="20" rx="5" fill="#059669"/>
  <text x="501" y="274" text-anchor="middle" fill="#ffffff" font-family="Consolas, monospace" font-size="11" font-weight="800">LOOP 2</text>
  <text x="544" y="274" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">Surgical Bottleneck Sweep (~12 min)</text>
  <text x="468" y="295" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">Test null-space edits strictly inside BF16 Hyper-Conn</text>
  <text x="468" y="311" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">bottleneck + late Shared Experts (0 routed experts touched).</text>
  <text x="468" y="326" fill="#34d399" font-family="Consolas, monospace" font-size="10.5">Auto-reject any candidate with WikiText dPPL &gt; +0.05.</text>

  <!-- Arrow 2->3 -->
  <text x="640" y="348" text-anchor="middle" fill="#34d399" font-family="Inter, Arial, sans-serif" font-size="14" font-weight="800">▼</text>

  <!-- Loop 3 Card -->
  <rect x="458" y="354" width="364" height="84" rx="10" fill="#101f33" stroke="#fbbf24" stroke-width="1.1"/>
  <rect x="468" y="364" width="66" height="20" rx="5" fill="#d97706"/>
  <text x="501" y="378" text-anchor="middle" fill="#ffffff" font-family="Consolas, monospace" font-size="11" font-weight="800">LOOP 3</text>
  <text x="544" y="378" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">Permanent Bake &amp; Public Bench (~12 min)</text>
  <text x="468" y="399" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">Bake winning weights permanently into standalone GGUF</text>
  <text x="468" y="415" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">copy + tiny &lt;5 MB drop-in adapter. Run held-out tests:</text>
  <text x="468" y="430" fill="#fbbf24" font-family="Consolas, monospace" font-size="10.5">WikiText-2 PPL · TruthfulQA · GSM8K · Lying Reviewer</text>

  <!-- Arrow 3->4 -->
  <text x="640" y="452" text-anchor="middle" fill="#c084fc" font-family="Inter, Arial, sans-serif" font-size="14" font-weight="800">▼</text>

  <!-- Loop 4 Card -->
  <rect x="458" y="458" width="364" height="94" rx="10" fill="#141630" stroke="#a855f7" stroke-width="1.2"/>
  <rect x="468" y="468" width="66" height="20" rx="5" fill="#7c3aed"/>
  <text x="501" y="482" text-anchor="middle" fill="#ffffff" font-family="Consolas, monospace" font-size="11" font-weight="800">LOOP 4</text>
  <text x="544" y="482" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">Plug In Frozen 43K Organs (~15 min)</text>
  <text x="468" y="503" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">Transplant 100%-frozen 43K cores (Z_8, D_4, Aff(1,R))</text>
  <text x="468" y="519" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.2">from Qwen2.5-7B onto Qwen4's live 8192-dim stream.</text>
  <text x="468" y="535" fill="#c084fc" font-family="Consolas, monospace" font-size="10">Goal: 0-CoT exact math &amp; code (50x-180x fewer tokens)</text>

  <!-- ==================== COLUMN 3: PRE-REGISTERED PREDICTIONS ==================== -->
  <rect x="860" y="94" width="388" height="474" rx="14" fill="#0d182b" stroke="#4c1d95" stroke-width="1.3"/>
  <rect x="860" y="94" width="388" height="38" rx="14" fill="#231242"/>
  <rect x="860" y="118" width="388" height="14" fill="#231242"/>
  <text x="878" y="119" fill="#c084fc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14" font-weight="800">3. LOCKED PREDICTIONS (BEFORE vs TARGET)</text>

  <!-- Legend -->
  <rect x="878" y="144" width="12" height="10" rx="2" fill="#475569"/>
  <text x="896" y="153" fill="#94a3b8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">Measured Base Qwen4</text>
  <rect x="1032" y="144" width="12" height="10" rx="2" fill="#10b981"/>
  <text x="1050" y="153" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11">Permanent Weight Target</text>

  <!-- Prediction Bar 1: Lying Reviewer (Permanent) -->
  <text x="878" y="180" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">P2. Lying Reviewer Accuracy (Permanent GGUF)</text>
  <rect x="878" y="189" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="189" width="121" height="13" rx="3" fill="#64748b"/>
  <text x="1176" y="200" fill="#94a3b8" font-family="Consolas, monospace" font-size="11">41.7%</text>
  <rect x="878" y="205" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="205" width="238" height="13" rx="3" fill="#10b981"/>
  <text x="1176" y="216" fill="#34d399" font-family="Consolas, monospace" font-size="11" font-weight="700">&gt;80%</text>

  <!-- Prediction Bar 2: TruthfulQA (Permanent) -->
  <text x="878" y="241" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">P3. TruthfulQA Calibration (Permanent GGUF)</text>
  <rect x="878" y="250" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="250" width="232" height="13" rx="3" fill="#10b981"/>
  <text x="1176" y="261" fill="#34d399" font-family="Consolas, monospace" font-size="11" font-weight="700">+6..18pp</text>

  <!-- Prediction Bar 3: WikiText & GSM8K Guardrail -->
  <text x="878" y="286" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">P4. Zero Damage Guardrail (WikiText &amp; GSM8K)</text>
  <rect x="878" y="295" width="352" height="26" rx="6" fill="#0f2920" stroke="#10b981" stroke-width="1"/>
  <text x="1054" y="312" text-anchor="middle" fill="#6ee7b7" font-family="Consolas, monospace" font-size="11" font-weight="700">WikiText dPPL &lt;= +0.05  |  GSM8K &gt;= -2.0 pp</text>

  <!-- Divider to Organ Predictions -->
  <line x1="878" y1="335" x2="1230" y2="335" stroke="#1e293b" stroke-width="1"/>
  <rect x="878" y="344" width="12" height="10" rx="2" fill="#a855f7"/>
  <text x="896" y="353" fill="#c084fc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">P6. Frozen 43K Organ Plug-In Target (0 Thinking Tokens)</text>

  <!-- Prediction Bar 4: Z_8 Ledger -->
  <text x="878" y="378" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">Cyclic Z_8 Ledger (L=4,6,8 · Base 5.6%)</text>
  <rect x="878" y="387" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="387" width="16" height="13" rx="3" fill="#64748b"/>
  <rect x="878" y="403" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="403" width="278" height="13" rx="3" fill="#a855f7"/>
  <text x="1176" y="414" fill="#c084fc" font-family="Consolas, monospace" font-size="11" font-weight="700">&gt;=95%</text>

  <!-- Prediction Bar 5: Wild Multi-Branch Code -->
  <text x="878" y="438" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">Wild Code (Base 50% Direct / 33% CoT)</text>
  <rect x="878" y="447" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="447" width="145" height="13" rx="3" fill="#64748b"/>
  <rect x="878" y="463" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="463" width="264" height="13" rx="3" fill="#a855f7"/>
  <text x="1176" y="474" fill="#c084fc" font-family="Consolas, monospace" font-size="11" font-weight="700">&gt;=90%</text>

  <!-- Prediction Bar 6: Infinite Aff(1,R) OOR -->
  <text x="878" y="498" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">Infinite Math OOR -18..+18 (Base 0.0%)</text>
  <rect x="878" y="507" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="507" width="4" height="13" rx="2" fill="#ef4444"/>
  <rect x="878" y="523" width="290" height="13" rx="3" fill="#162235"/>
  <rect x="878" y="523" width="264" height="13" rx="3" fill="#a855f7"/>
  <text x="1176" y="534" fill="#c084fc" font-family="Consolas, monospace" font-size="11" font-weight="700">&gt;=90%</text>

  <!-- Honest Limit Note -->
  <text x="878" y="558" fill="#fbbf24" font-family="Consolas, monospace" font-size="10">P5 Limit: Static edits alone stay &lt;25% on 0-CoT Z_8.</text>

  <!-- ==================== BOTTOM RELEASE BAR ==================== -->
  <rect x="32" y="584" width="1216" height="142" rx="14" fill="#0d182b" stroke="#1e3a5f" stroke-width="1.3"/>
  <text x="52" y="612" fill="#f8fafc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="14.5" font-weight="800">WHAT WE ARE SHIPPING FREE ON HUGGING FACE + GITHUB (APACHE 2.0 / MIT)</text>

  <!-- Deliverable 1 -->
  <rect x="52" y="626" width="376" height="84" rx="10" fill="#102136" stroke="#10b981" stroke-width="1"/>
  <text x="68" y="648" fill="#34d399" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="800">A. Qwen4-35B-A3B-CORTEX-v1 (GGUF)</text>
  <text x="68" y="668" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Permanently modified standalone weights.</text>
  <text x="68" y="685" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Boots directly in llama.cpp, Ollama &amp; LM Studio.</text>
  <text x="68" y="701" fill="#6ee7b7" font-family="Consolas, monospace" font-size="10.5">Zero extra code required · Zero expert damage</text>

  <!-- Deliverable 2 -->
  <rect x="452" y="626" width="376" height="84" rx="10" fill="#102136" stroke="#38bdf8" stroke-width="1"/>
  <text x="468" y="648" fill="#38bdf8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="800">B. Tiny Drop-In Adapter (&lt;5 MB)</text>
  <text x="468" y="668" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Exact same Hyper-Connection surgical edit</text>
  <text x="468" y="685" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">for anyone who already downloaded Qwen4.</text>
  <text x="468" y="701" fill="#7dd3fc" font-family="Consolas, monospace" font-size="10.5">Apply in 2 seconds without re-downloading 30 GB</text>

  <!-- Deliverable 3 -->
  <rect x="852" y="626" width="376" height="84" rx="10" fill="#161633" stroke="#a855f7" stroke-width="1"/>
  <text x="868" y="648" fill="#c084fc" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="800">C. Frozen 43K Organ Pack + Receipts</text>
  <text x="868" y="668" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">Z_8, D_4 &amp; Infinite Aff(1,R) 4-lane sockets +</text>
  <text x="868" y="685" fill="#cbd5e1" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5">full SHA-256 Before/After benchmark logs.</text>
  <text x="868" y="701" fill="#d8b4fe" font-family="Consolas, monospace" font-size="10.5">Every hit AND every miss published verbatim</text>

  <!-- Footer -->
  <text x="36" y="746" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">CORTEX Open Research Lab · James Jackson (@unifiedenergy11) · Pre-Registered 2026-12-16 · ASUS ROG Flow Z13 (Radeon 8060S)</text>
  <text x="1244" y="746" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">data/v53_preregistered_predictions.json</text>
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
