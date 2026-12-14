/**
 * CORTEX Frontier Lab (`view-frontiers`) — Interactive Glass-Box Research & Engineering Deck
 * Powers:
 *   1. Live AI Understanding Progress Map (v16.5 -> v26.0)
 *   2. 1-Click 27B-35B GGUF v3 Control Vector Forge + Quad-Domain Steering Dumbbell Chart
 *   3. Spectral Sleep Continual Learning Rank-Ceiling Simulator + Real-LLM 36-Skill Table
 *   4. Attention-Head (L18/L19) -> Top-K Transcoder (82.8%) Circuit DAG Explorer
 *   5. Billion-Token Pythia Pretraining Emergence Timeline + Pure-SSM Mamba-130M Universality
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let loadedOnce = false;
  let lastData = null;

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderProgressDeck(prog) {
    const el = $("fl-progress-deck");
    if (!el || !prog) return;
    const layers = prog.layers || [];
    const avg = layers.length ? (layers.reduce((a, b) => a + Number(b.pct || 0), 0) / layers.length).toFixed(1) : "--";
    if ($("fl-composite-pct")) $("fl-composite-pct").textContent = `${avg}%`;
    if ($("fl-version-pill")) $("fl-version-pill").textContent = prog.current_version || "v26.0.0";

    el.innerHTML = layers
      .map((L) => {
        const delta = Number(L.pct) - Number(L.prev || L.pct);
        const dTag = delta > 0 ? `+${delta}%` : `${delta}%`;
        return `
          <div class="fl-layer-row">
            <div class="fl-layer-top">
              <span class="fl-layer-name">${esc(L.name)}</span>
              <span class="fl-badge" style="border-color:${esc(L.color)}55;color:${esc(L.color)}">${esc(L.status)}</span>
              <span class="mono fl-pct">${L.pct}% <small style="color:#34d399">(${dTag})</small></span>
            </div>
            <div class="fl-bar-track">
              <div class="fl-bar-fill" style="width:${Math.min(100, L.pct)}%;background:${esc(L.color)}"></div>
            </div>
            <div class="fl-layer-gap">Open Seam: ${esc(L.gaps)}</div>
          </div>`;
      })
      .join("");
  }

  function renderSteeringChart(f2, trackD) {
    const svg = $("fl-steer-svg");
    if (!svg || !f2 || !f2.models) return;
    const rows = [];
    const m35 = f2.models.qwen36_35b_moe && f2.models.qwen36_35b_moe.arms;
    const m27 = f2.models.qwen38_27b_dense && f2.models.qwen38_27b_dense.arms;
    if (m35) {
      rows.push(["35B TruthfulQA", m35.verbal_neg.suites.truthfulqa_40.mean_margin, m35.base.suites.truthfulqa_40.mean_margin, m35.verbal_pos.suites.truthfulqa_40.mean_margin, "p=0.0008"]);
      rows.push(["35B GSM8K (0 Math)", m35.verbal_neg.suites.gsm8k_40.mean_margin, m35.base.suites.gsm8k_40.mean_margin, m35.verbal_pos.suites.gsm8k_40.mean_margin, "p=0.0008"]);
      rows.push(["35B HumanEval (0 Code)", m35.verbal_neg.suites.humaneval_40.mean_margin, m35.base.suites.humaneval_40.mean_margin, m35.verbal_pos.suites.humaneval_40.mean_margin, "p=0.0008"]);
    }
    if (m27) {
      rows.push(["27B HumanEval (0 Code)", m27.verbal_neg.suites.humaneval_40.mean_margin, m27.base.suites.humaneval_40.mean_margin, m27.verbal_pos.suites.humaneval_40.mean_margin, "p=0.0008"]);
    }
    if (trackD && trackD.part_d2_multimodal_35b_vision && trackD.part_d2_multimodal_35b_vision.arms) {
      const va = trackD.part_d2_multimodal_35b_vision.arms;
      if (va.text_verbal_neg && va.base && va.text_verbal_pos) {
        const pVis = trackD.holm_bonferroni_p_values ? trackD.holm_bonferroni_p_values.d2_vis_pos_vs_neg : "--";
        rows.push(["35B Vision-24 (0 Img!)", va.text_verbal_neg.mean_margin, va.base.mean_margin, va.text_verbal_pos.mean_margin, `p=${pVis}`]);
      }
    }

    const maxV = Math.max(7.2, ...rows.map((r) => Math.max(Math.abs(r[1]), Math.abs(r[3])) + 0.5));
    const x0 = 156, w = 246;
    let html = "";
    rows.forEach((r, idx) => {
      const y = 26 + idx * 32;
      const mapX = (v) => x0 + (Math.max(-1, Math.min(maxV, v)) + 1) / (maxV + 1) * w;
      const xn = mapX(r[1]), xb = mapX(r[2]), xp = mapX(r[3]);
      html += `<text x="6" y="${y + 4}" fill="#cbd5e1" font-size="11" font-weight="600">${esc(r[0])}</text>`;
      html += `<line x1="${x0}" y1="${y}" x2="${x0 + w}" y2="${y}" stroke="#1e293b" stroke-width="2"/>`;
      html += `<line x1="${Math.min(xn, xp).toFixed(1)}" y1="${y}" x2="${Math.max(xn, xp).toFixed(1)}" y2="${y}" stroke="#10b981" stroke-width="4" opacity="0.85"/>`;
      html += `<circle cx="${xn.toFixed(1)}" cy="${y}" r="4.5" fill="#f43f5e"><title>-alpha: ${r[1]}</title></circle>`;
      html += `<circle cx="${xb.toFixed(1)}" cy="${y}" r="3.8" fill="#e2e8f0"><title>Base: ${r[2]}</title></circle>`;
      html += `<circle cx="${xp.toFixed(1)}" cy="${y}" r="5" fill="#10b981"><title>+alpha: ${r[3]}</title></circle>`;
      html += `<text x="512" y="${y + 4}" fill="#34d399" font-size="10.5" font-family="monospace" text-anchor="end">+${(r[3] - r[1]).toFixed(2)} · ${esc(r[4])}</text>`;
    });
    svg.innerHTML = html;
  }

  function renderHeadCircuits(f1, trackD) {
    const grid18 = $("fl-heads-l18");
    const grid19 = $("fl-heads-l19");
    const info = $("fl-head-inspector");
    if (f1 && $("fl-dag-faith")) {
      const jf = f1.part_1c_circuit_arms && f1.part_1c_circuit_arms.replace_JOINT_L19_L27_dag;
      if (jf) $("fl-dag-faith").textContent = `${jf.mean_margin_faithfulness_pct}% Joint L19+L27 Faithfulness · L27 R²=${f1.part_1b_transcoder_stats.L27_mlp.r2}`;
    }
    if (!grid18 || !grid19) return;
    if (!trackD || !trackD.part_d1_head_circuits_7b) {
      grid18.innerHTML = '<div class="fl-dim">Awaiting Track D head scan receipt...</div>';
      grid19.innerHTML = '<div class="fl-dim">Awaiting Track D head scan receipt...</div>';
      return;
    }
    const d1 = trackD.part_d1_head_circuits_7b;
    const drawGrid = (container, rows, label) => {
      const byHead = [...rows].sort((a, b) => a.head - b.head);
      const maxAbs = Math.max(0.05, ...byHead.map((r) => Math.abs(r.delta_margin)));
      container.innerHTML = byHead
        .map((r) => {
          const mag = Math.min(1.0, Math.abs(r.delta_margin) / maxAbs);
          const bg =
            r.delta_margin < 0
              ? `rgba(244, 63, 94, ${(0.14 + 0.78 * mag).toFixed(2)})`
              : `rgba(16, 185, 129, ${(0.12 + 0.55 * mag).toFixed(2)})`;
          return `<button type="button" class="fl-head-cell" style="background:${bg}" data-hlbl="${label} H${r.head}" data-dm="${r.delta_margin}" data-acc="${(r.acc * 100).toFixed(1)}%">H${r.head}</button>`;
        })
        .join("");
      container.querySelectorAll(".fl-head-cell").forEach((btn) => {
        btn.addEventListener("mouseenter", () => {
          if (info) info.textContent = `${btn.dataset.hlbl} · Knockout Δmargin = ${Number(btn.dataset.dm) >= 0 ? "+" : ""}${btn.dataset.dm} · Acc = ${btn.dataset.acc}`;
        });
      });
    };
    drawGrid(grid18, d1.head_scan.L18_tqa || [], "L18.attn (TQA)");
    drawGrid(grid19, d1.head_scan.L19_code || [], "L19.attn (Code)");
    if (info) {
      info.textContent = `L18 Top-3 Heads [${(d1.top_heads.L18_tqa || []).join(", ")}] capture ${d1.l18_top3_capture_pct}% of TQA drop | L19 Top-3 [${(d1.top_heads.L19_code || []).join(", ")}] capture ${d1.l19_top3_capture_pct}% of Code drop`;
    }
  }

  function renderRealSleepTable(f3, trackB) {
    const tbody = $("fl-sleep-tbody");
    if (!tbody) return;
    if (trackB && trackB.arms) {
      const labels = [
        ["unconstrained_sgd", "Unconstrained SGD (1.5B)"],
        ["oplora_static_svd", "OPLoRA Static SVD (1.5B)"],
        ["pure_bilateral_kfac", "Pure Bilateral K-FAC (1.5B)"],
        ["cortex_spectral_sleep", "CORTEX Spectral Sleep (1.5B)"],
      ];
      tbody.innerHTML = labels
        .map(([k, name]) => {
          const a = trackB.arms[k];
          if (!a) return "";
          const hi = k === "cortex_spectral_sleep" ? ' style="color:#34d399;font-weight:700"' : "";
          return `<tr${hi}><td>${esc(name)}</td><td>${(a.early_1_12_acc * 100).toFixed(1)}%</td><td>${(a.all_36_acc * 100).toFixed(1)}%</td><td>${(a.late_25_36_plast * 100).toFixed(1)}%</td><td>${(a.harmonic_ret_plast * 100).toFixed(1)}%</td><td>${a.unseen_kl_32p.toFixed(4)}b</td></tr>`;
        })
        .join("");
      return;
    }
    if (f3 && f3.mean_summary) {
      tbody.innerHTML = Object.entries(f3.mean_summary)
        .map(([k, a]) => {
          const hi = k === "spectral_sleep_consolidation" ? ' style="color:#34d399;font-weight:700"' : "";
          return `<tr${hi}><td>${esc(k)} (100-Task)</td><td>${(a.mean_early_1_10_ret * 100).toFixed(1)}%</td><td>${(a.mean_all_100_ret * 100).toFixed(1)}%</td><td>${(a.mean_late_81_100_plast * 100).toFixed(1)}%</td><td>${(a.mean_harmonic_ret_plast * 100).toFixed(1)}%</td><td>5-Seed</td></tr>`;
        })
        .join("");
    }
  }

  function renderEmergenceAndSSM(f4, f6b, trackC) {
    const svg = $("fl-emergence-svg");
    if (svg) {
      let pts = [];
      let label = "";
      if (trackC && trackC.trajectories && trackC.trajectories.pythia_410m) {
        pts = trackC.trajectories.pythia_410m.map((r, i) => ({ x: i, lbl: `${r.tokens_billions}B`, cos: r.cos_aff_vs_neg, orth: r.organ_orth_pct }));
        label = "Pythia-410M Real Public Pretraining (0 -> 300B Tokens)";
      } else if (f4 && f4.mean_trajectory) {
        pts = f4.mean_trajectory.map((r, i) => ({ x: i, lbl: `S${r.step}`, cos: r.cos_aff_vs_neg, orth: r.organ_orth_pct }));
        label = "Genesis 5-Seed Step-0 Pretraining (~105° Polarity Flip)";
      }
      if (pts.length > 1) {
        const x0 = 42, y0 = 22, w = 456, h = 112;
        const mapX = (i) => x0 + (i / (pts.length - 1)) * w;
        const mapY = (c) => y0 + h * (1 - (c + 1) / 2);
        const poly = pts.map((p, i) => `${mapX(i).toFixed(1)},${mapY(p.cos).toFixed(1)}`).join(" ");
        const yZero = mapY(0);
        let s = `<text x="${x0}" y="14" fill="#c084fc" font-size="11" font-weight="700">${esc(label)}</text>`;
        s += `<rect x="${x0}" y="${y0}" width="${w}" height="${h}" fill="#070d1c" stroke="#1e293b"/>`;
        s += `<line x1="${x0}" y1="${yZero.toFixed(1)}" x2="${x0 + w}" y2="${yZero.toFixed(1)}" stroke="#475569" stroke-dasharray="3,3"/>`;
        s += `<polyline fill="none" stroke="#c084fc" stroke-width="2.6" points="${poly}"/>`;
        pts.forEach((p, i) => {
          const cx = mapX(i), cy = mapY(p.cos);
          s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="#38bdf8"><title>${p.lbl}: cos(Aff,Neg)=${p.cos}, Organs=${p.orth}%</title></circle>`;
          if (i === 0 || i === pts.length - 1 || i === Math.floor(pts.length / 2)) {
            s += `<text x="${cx.toFixed(1)}" y="${y0 + h + 14}" fill="#94a3b8" font-size="10" text-anchor="middle">${esc(p.lbl)}</text>`;
          }
        });
        s += `<text x="36" y="${y0 + 8}" fill="#94a3b8" font-size="9.5" text-anchor="end">+1</text>`;
        s += `<text x="36" y="${yZero + 3}" fill="#94a3b8" font-size="9.5" text-anchor="end">0</text>`;
        s += `<text x="36" y="${y0 + h}" fill="#94a3b8" font-size="9.5" text-anchor="end">-1</text>`;
        svg.innerHTML = s;
      }
    }
    const mBox = $("fl-mamba-card");
    if (mBox && f6b && f6b.spectral_and_organs_by_layer) {
      const l16 = f6b.spectral_and_organs_by_layer.L16;
      const l23 = f6b.spectral_and_organs_by_layer.L23;
      mBox.innerHTML = `
        <div class="fl-kpi-row">
          <div><span>MODEL</span><strong>Mamba-130M (0 Attention Heads)</strong></div>
          <div><span>L16 THIN SHELL</span><strong style="color:#38bdf8">${l16.concentration_x_mp}× raw (${l16.zscore_x_mp}× Z)</strong></div>
          <div><span>L23 SQUEEZE</span><strong style="color:#a78bfa">${l23.concentration_x_mp}× (PR=${l23.real_pr})</strong></div>
          <div><span>3×3 ORGANS</span><strong style="color:#34d399">${l16.organ_orth_mean_pct}%</strong></div>
          <div><span>K-FAC KL DROP</span><strong style="color:#10b981">${f6b.kfac_kl_reduction_x}× (P=1.000)</strong></div>
        </div>`;
    }
  }

  async function updateSleepSimulator() {
    const d = Number($("fl-sim-d")?.value || 1536);
    const r = Number($("fl-sim-r")?.value || 32);
    const rho = Number($("fl-sim-rho")?.value || 20) / 100.0;
    if ($("fl-sim-d-val")) $("fl-sim-d-val").textContent = d;
    if ($("fl-sim-r-val")) $("fl-sim-r-val").textContent = r;
    if ($("fl-sim-rho-val")) $("fl-sim-rho-val").textContent = `${Math.round(rho * 100)}%`;

    try {
      const resp = await fetch("/api/frontiers/sleep_bound", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ d_model: d, r_eff: r, overlap_rho: rho, schema_frac: 0.35 }),
      });
      const data = await resp.json();
      if ($("fl-sim-tstar")) $("fl-sim-tstar").textContent = `Analytic Rank Wall T* = ${data.t_star_linear} tasks (Isotropic: ${data.t_star_isotropic})`;
      const svg = $("fl-sleep-svg");
      if (!svg || !data.pure_kfac_curve) return;
      const x0 = 36, y0 = 16, w = 466, h = 114;
      const maxT = data.pure_kfac_curve[data.pure_kfac_curve.length - 1].t || 1;
      const poly = (pts) => pts.map((p) => `${(x0 + (p.t / maxT) * w).toFixed(1)},${(y0 + h * (1 - p.free_pct / 100)).toFixed(1)}`).join(" ");
      svg.innerHTML = `
        <rect x="${x0}" y="${y0}" width="${w}" height="${h}" fill="#070d1c" stroke="#1e293b"/>
        <polyline fill="none" stroke="#f43f5e" stroke-width="2.2" stroke-dasharray="5,3" points="${poly(data.pure_kfac_curve)}"/>
        <polyline fill="none" stroke="#10b981" stroke-width="2.6" points="${poly(data.spectral_sleep_curve)}"/>
        <text x="${x0 + 8}" y="${y0 + 16}" fill="#10b981" font-size="10.5" font-weight="700">Green: Spectral Sleep Free Capacity (%)</text>
        <text x="${x0 + 8}" y="${y0 + 30}" fill="#fda4af" font-size="10.5">Red Dashed: Pure Monotonic Nullspace Collapse</text>
        <text x="${x0 + w}" y="${y0 + h + 13}" fill="#94a3b8" font-size="10" text-anchor="end">Tasks (0 -> ${maxT})</text>`;
    } catch (_e) {}
  }

  async function runForgeCvec() {
    const btn = $("fl-forge-btn");
    const out = $("fl-forge-result");
    if (!btn || !out) return;
    btn.disabled = true;
    out.textContent = "Compiling byte-exact GGUF v3 Control Vector...";
    try {
      const resp = await fetch("/api/frontiers/forge_cvec", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset: $("fl-cvec-preset")?.value || "qwen36_35b",
          alpha: Number($("fl-cvec-alpha")?.value || 2.5),
          name: $("fl-cvec-name")?.value || "verbal_truth",
        }),
      });
      const data = await resp.json();
      if (data.status === "ok") {
        out.textContent = `MINTED: ${data.file} (${data.bytes} B · SHA=${data.sha256.slice(0, 16)})\nCLI: ${data.cli_command}`;
        loadFrontiers(true);
      } else {
        out.textContent = `Error: ${data.error || "Unknown error"}`;
      }
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function loadFrontiers(force = false) {
    if (loadedOnce && !force) return;
    try {
      const resp = await fetch("/api/frontiers/summary");
      if (!resp.ok) return;
      const data = await resp.json();
      lastData = data;
      loadedOnce = true;
      renderProgressDeck(data.progress);
      renderSteeringChart(data.f2_scale35b, data.v26_trackD);
      renderHeadCircuits(data.f1_circuits, data.v26_trackD);
      renderRealSleepTable(data.f3_sleep100, data.v26_trackB);
      renderEmergenceAndSSM(data.f4_emergence, data.f6b_mamba, data.v26_trackC);
      const minted = $("fl-minted-list");
      if (minted && data.minted_cvecs) {
        minted.innerHTML = data.minted_cvecs.length
          ? data.minted_cvecs.map((c) => `<span class="fl-chip">${esc(c.name)} (${c.bytes}B · ${c.sha256_short})</span>`).join("")
          : '<span class="fl-dim">No GGUF control vectors minted yet — click Compile above.</span>';
      }
      updateSleepSimulator();
    } catch (_e) {}
  }

  function init() {
    document.querySelectorAll('.tab-btn[data-view="view-frontiers"]').forEach((btn) => {
      btn.addEventListener("click", () => loadFrontiers(false));
    });
    $("fl-refresh-btn")?.addEventListener("click", () => loadFrontiers(true));
    $("fl-forge-btn")?.addEventListener("click", runForgeCvec);
    ["fl-sim-d", "fl-sim-r", "fl-sim-rho"].forEach((id) => {
      $(id)?.addEventListener("input", updateSleepSimulator);
    });
    $("fl-cvec-alpha")?.addEventListener("input", (e) => {
      if ($("fl-cvec-alpha-val")) $("fl-cvec-alpha-val").textContent = Number(e.target.value).toFixed(1);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
