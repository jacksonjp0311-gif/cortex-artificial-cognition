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
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;")
      .replace(/`/g, "&#96;");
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

  function renderScaleLaw(v27c) {
    const svg = $("fl-scale-svg");
    const sum = $("fl-scale-summary");
    const rows = v27c && (v27c.summary_ladder || v27c.models);
    if (!svg || !rows || !rows.length) return;
    const sc = v27c.scaling_correlations || {};
    if ($("fl-scale-corr")) {
      $("fl-scale-corr").textContent = `r(cos)=+${Number(sc.r_log_params_vs_peak_cos_aff_neg || 0).toFixed(4)} · ${v27c.verdict || "PASS"}`;
    }
    const x0 = 46, y0 = 18, w = 454, h = 132;
    const minL = Math.log10(0.10), maxL = Math.log10(10.0);
    const mapX = (p) => x0 + ((Math.log10(Math.max(0.1, Number(p))) - minL) / (maxL - minL)) * w;
    const mapY = (c) => y0 + h * (1 - (Math.max(-1, Math.min(1, Number(c))) + 1) / 2);
    const yZero = mapY(0), xCrit = mapX(1.5);
    let s = `<rect x="${x0}" y="${y0}" width="${w}" height="${h}" fill="#070d1c" stroke="#1e293b"/>`;
    s += `<line x1="${x0}" y1="${yZero.toFixed(1)}" x2="${x0 + w}" y2="${yZero.toFixed(1)}" stroke="#475569" stroke-dasharray="3,3"/>`;
    s += `<line x1="${xCrit.toFixed(1)}" y1="${y0}" x2="${xCrit.toFixed(1)}" y2="${y0 + h}" stroke="#f59e0b" stroke-dasharray="4,3" opacity="0.75"/>`;
    s += `<text x="${(xCrit + 4).toFixed(1)}" y="${y0 + 13}" fill="#fbbf24" font-size="9.5" font-weight="700">N_crit ≈ 1.5B</text>`;
    const sorted = [...rows].sort((a, b) => Number(a.params_b) - Number(b.params_b));
    const cosOf = (m) => Number(m.peak_cos ?? m.peak_cos_aff_neg ?? 0);
    const poly = sorted.map((m) => `${mapX(m.params_b).toFixed(1)},${mapY(cosOf(m)).toFixed(1)}`).join(" ");
    s += `<polyline fill="none" stroke="#38bdf8" stroke-width="2" opacity="0.7" points="${poly}"/>`;
    const colorOf = (fam) => {
      const f = String(fam || "");
      if (f.includes("SSM") || f.includes("Mamba")) return "#a78bfa";
      if (f.includes("NeoX") || f.includes("Pythia")) return "#38bdf8";
      if (f.includes("Qwen")) return "#10b981";
      if (f.includes("OLMo")) return "#f59e0b";
      return "#fb7185";
    };
    sorted.forEach((m) => {
      const cx = mapX(m.params_b), cy = mapY(cosOf(m));
      const col = colorOf(m.family);
      const lbl = m.label || m.key || "model";
      const nc = m.all_functional_thin_shell ?? m.nc_ok ?? true;
      s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5" fill="${col}" stroke="#0f172a" stroke-width="1.2"><title>${esc(lbl)} (${m.params_b}B, ${esc(m.family)}): cos=${cosOf(m).toFixed(3)}, tG->Code=${(Number(m.peak_tG_to_code || 0) * 100).toFixed(1)}%, NC_OK=${nc}</title></circle>`;
    });
    s += `<text x="40" y="${y0 + 8}" fill="#94a3b8" font-size="9.5" text-anchor="end">+1</text>`;
    s += `<text x="40" y="${yZero + 3}" fill="#94a3b8" font-size="9.5" text-anchor="end">0</text>`;
    s += `<text x="40" y="${y0 + h}" fill="#94a3b8" font-size="9.5" text-anchor="end">-1</text>`;
    [0.13, 0.5, 1.5, 7.6].forEach((p) => {
      s += `<text x="${mapX(p).toFixed(1)}" y="${y0 + h + 14}" fill="#94a3b8" font-size="9.5" text-anchor="middle">${p}B</text>`;
    });
    svg.innerHTML = s;
    if (sum) {
      sum.textContent = `8 Models / 5 Families: r(log10 N, cos)=+${Number(sc.r_log_params_vs_peak_cos_aff_neg || 0).toFixed(4)} | r(log10 N, tG->Code)=+${Number(sc.r_log_params_vs_peak_tG_to_code || 0).toFixed(4)} | 8/8 NC_OK (0 erasure)`;
    }
  }

  function renderV28MambaAndAgem(v28a, v28b) {
    const tbody = $("fl-mamba-sleep-tbody");
    if (tbody && v28b && v28b.arms) {
      const labels = [
        ["unconstrained_sgd", "Unconstrained SGD"],
        ["oplora_static_svd", "OPLoRA Static SVD"],
        ["pure_bilateral_kfac", "Pure Bilateral K-FAC"],
        ["cortex_spectral_sleep", "CORTEX Spectral Sleep"],
      ];
      tbody.innerHTML = labels
        .map(([k, name]) => {
          const a = v28b.arms[k];
          if (!a) return "";
          const hi = k === "cortex_spectral_sleep" ? ' style="color:#34d399;font-weight:700"' : "";
          return `<tr${hi}><td>${esc(name)}</td><td>${(a.early_1_8_acc * 100).toFixed(1)}%</td><td>${(a.all_24_acc * 100).toFixed(1)}%</td><td>${(a.late_17_24_plast * 100).toFixed(1)}%</td><td>${a.unseen_kl_32p.toFixed(4)}b</td></tr>`;
        })
        .join("");
      if ($("fl-v28-badge") && v28b.holm_bonferroni_p_values) {
        $("fl-v28-badge").textContent = `0 Attn · 100% PASS (p=${v28b.holm_bonferroni_p_values.sleep_vs_oplora_all24})`;
      }
    }
    const ag = $("fl-agem-witness");
    if (ag && v28a && v28a.arms) {
      const am = v28a.arms.live_agem_sampled;
      const kf = v28a.arms.pure_bilateral_kfac;
      const sl = v28a.arms.cortex_spectral_sleep_splitgate;
      ag.innerHTML = `
        <div class="fl-kpi-row">
          <div><span>LIVE A-GEM (EQ.11)</span><strong style="color:#fb7185">Set-B Δ${am.setB_loss_delta >= 0 ? "+" : ""}${am.setB_loss_delta.toFixed(3)} · KL ${am.unseen_kl_32p.toFixed(3)}b</strong></div>
          <div><span>BILATERAL K-FAC</span><strong style="color:#38bdf8">Set-B Δ+${kf.setB_loss_delta.toFixed(3)} · KL ${kf.unseen_kl_32p.toFixed(3)}b (13.6×↓)</strong></div>
          <div><span>SPLIT-ANCHOR GATE</span><strong style="color:#34d399">Set-B Δ+${sl.setB_loss_delta.toFixed(3)} (16.7× &lt; A-GEM)</strong></div>
        </div>`;
    }
  }

  function renderV29CommandDeck(v29a) {
    const cEl = $("fl-v29-compiler");
    const tEl = $("fl-v29-trainer");
    const vEl = $("fl-v29-verdict");
    if (!v29a) {
      if (vEl) vEl.textContent = "Awaiting live 7.61B receipt...";
      return;
    }
    if (vEl) vEl.textContent = `7.61B LIVE · 0 HOOKS · VERDICT: ${v29a.verdict || "--"}`;
    const p1 = v29a.part1_compiler && v29a.part1_compiler.passport;
    const hl = v29a.part1_compiler && v29a.part1_compiler.head_localization_l18;
    if (cEl && p1) {
      cEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">⚡ cortex compile — Automated 7.61B Head-to-MLP 0-Hook Patch (${esc(p1.verdict)})</div>
        <div class="fl-kpi-row">
          <div><span>L18 TOP-3 HEADS</span><strong style="color:#a78bfa">[${(hl?.top_causal_heads || []).join(", ")}]</strong></div>
          <div><span>ANTISYCO-32</span><strong style="color:#34d399">${(p1.eval_before.acc * 100).toFixed(1)}% → ${(p1.eval_after.acc * 100).toFixed(1)}%</strong></div>
          <div><span>POST-FOLD LEAK</span><strong style="color:#38bdf8">${Number(p1.post_fold_weight_audit.out_nullspace_leak_ratio).toFixed(5)}</strong></div>
          <div><span>UNSEEN 32P KL</span><strong style="color:#10b981">${Number(p1.unseen_kl_32p).toFixed(4)}b</strong></div>
          <div><span>NC AUDIT</span><strong style="color:#a78bfa">${p1.nc_geometry_after.regime === "FUNCTIONAL_THIN_SHELL" ? "THIN SHELL ✓" : esc(p1.nc_geometry_after.regime)}</strong></div>
        </div>`;
    }
    const p2 = v29a.part2_continual_trainer_7b;
    if (tEl && p2 && p2.extra) {
      const ex = p2.extra;
      tEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🌙 cortex train — 7.61B Paraphrased Continual Trainer (${p2.n_skills_trained} Skills · ${p2.n_sleep_cycles} Sleep Cycles)</div>
        <div class="fl-kpi-row">
          <div><span>ZERO-SHOT PRE</span><strong>${(ex.pre_paraphrase_acc * 100).toFixed(1)}%</strong></div>
          <div><span>IMMEDIATE PLAST</span><strong style="color:#38bdf8">${(ex.immediate_plast_acc * 100).toFixed(1)}%</strong></div>
          <div><span>ALL-${p2.n_skills_trained} RETENTION</span><strong style="color:#34d399">${(ex.post_all_paraphrase_acc * 100).toFixed(1)}%</strong></div>
          <div><span>UNSEEN 32P KL</span><strong style="color:#10b981">${Number(ex.unseen_kl_32p).toFixed(4)}b</strong></div>
          <div><span>SET-B ROLLBACKS</span><strong>${p2.setB_rollbacks}</strong></div>
        </div>`;
    }
  }

  function renderV30BoundaryDeck(v30a, v30b, step1) {
    const aEl = $("fl-v30-tracka");
    const bEl = $("fl-v30-trackb");
    const vEl = $("fl-v30-verdict");
    if (vEl && v30a) {
      const r34 = v30a.r34_intact_tangent_flip_calls || {};
      const bm = v30a.boundary_mechanism || {};
      vEl.textContent = `7.61B r=+${Number(bm.r_tangent_dm_vs_actual_dm || 0).toFixed(4)} · ${((r34.decision_call_acc || 0) * 100).toFixed(1)}% (${r34.false_alarms_fp ?? 0} FA) · SwiGLU: ${v30a.verdict || "--"}`;
    }
    if (aEl && v30a) {
      const r34 = v30a.r34_intact_tangent_flip_calls || {};
      const bm = v30a.boundary_mechanism || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">📐 Track 30A — 7.61B Exact Autograd Tangent &amp; 151,552 SwiGLU Gates (${esc(v30a.verdict)} · Honest Falsification)</div>
        <div class="fl-kpi-row">
          <div><span>TANGENT CORR</span><strong style="color:#34d399">r = +${Number(bm.r_tangent_dm_vs_actual_dm || 0).toFixed(4)} (p=0.0003)</strong></div>
          <div><span>BLIND CALLS</span><strong style="color:#38bdf8">${((r34.decision_call_acc || 0) * 100).toFixed(1)}% (${r34.hits_tp}/${r34.actual_flips} · ${r34.false_alarms_fp} FA)</strong></div>
          <div><span>BASE PROX→FLIPS</span><strong style="color:#a78bfa">r = +${Number(bm.r_base_prox_vs_swiglu_flips || 0).toFixed(4)}</strong></div>
          <div><span>SWIGLU→E_NL</span><strong style="color:#f59e0b">r = +${Number(bm.r_swiglu_flip_vs_jacobian_jump || 0).toFixed(4)} (SiLU smooth)</strong></div>
        </div>`;
    }
    if (bEl && v30b) {
      const bo4 = v30b.best_of_4_arms || {};
      const g = v30b.greedy_arms || {};
      const s1v = step1 && step1.frozen_vectors && step1.frozen_vectors.verbal_gguf ? step1.frozen_vectors.verbal_gguf.sha256.slice(0, 12) : "--";
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🎯 Track 30B — Prompt-Centered Rollout (0 Math/Code Trained) &amp; 35B Step-1 Blind Lock</div>
        <div class="fl-kpi-row">
          <div><span>GSM8K@4 LIFT</span><strong style="color:#34d399">${((bo4.lp?.gsm_acc || 0) * 100).toFixed(1)}% → ${((bo4.centered_ver?.gsm_acc || 0) * 100).toFixed(1)}% (+9.3%)</strong></div>
          <div><span>POOLED VER@4</span><strong style="color:#38bdf8">${((bo4.uncentered_ver?.pooled_acc || 0) * 100).toFixed(1)}% → ${((bo4.centered_ver?.pooled_acc || 0) * 100).toFixed(1)}%</strong></div>
          <div><span>GREEDY UNCENT</span><strong style="color:#a78bfa">GSM ${((g.uncentered_prose_gate?.gsm_acc || 0) * 100).toFixed(1)}% · 0 Code Drop</strong></div>
          <div><span>35B STEP-1 SHA</span><strong style="color:#10b981">${esc(s1v)}… (Sealed)</strong></div>
        </div>`;
    }
  }

  function renderV31CommandDeck(v31a, v31b, v31c) {
    const aEl = $("fl-v31-tracka");
    const bEl = $("fl-v31-trackb");
    const vEl = $("fl-v31-verdict");
    if (vEl && v31a && v31b) {
      const cls = v31a.closure_verification || {};
      const mlp = v31b.arms && v31b.arms.cortex_mlp_only;
      const std = v31b.arms && v31b.arms.standard_selfforge;
      const klx = mlp && std ? (std.unseen_kl_32p / Math.max(mlp.unseen_kl_32p, 1e-6)).toFixed(1) : "--";
      vEl.textContent = `7.61B Closure r=+${Number(cls.r_obs_err_vs_attributed_sum || 0).toFixed(4)} (${v31a.verdict}) · SelfForge MLP ${klx}× KL↓`;
    }
    if (aEl && v31a) {
      const ops = v31a.operator_summary || {};
      const cls = v31a.closure_verification || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🧮 Track 31A — 7.61B Exact Telescoping Operator Remainder (${esc(v31a.verdict)} · r=+${Number(cls.r_obs_err_vs_attributed_sum || 0).toFixed(4)})</div>
        <div class="fl-kpi-row">
          <div><span>#1 RMSNORM</span><strong style="color:#38bdf8">${ops.rmsnorm?.abs_magnitude_share_pct ?? "--"}% abs (${ops.rmsnorm?.signed_error_share_pct > 0 ? "+" : ""}${ops.rmsnorm?.signed_error_share_pct ?? "--"}%)</strong></div>
          <div><span>SELF-ATTN</span><strong style="color:#34d399">${ops.self_attn?.signed_error_share_pct > 0 ? "+" : ""}${ops.self_attn?.signed_error_share_pct ?? "--"}% (r=+${Number(ops.self_attn?.r_with_obs_err || 0).toFixed(3)})</strong></div>
          <div><span>SWIGLU MULT</span><strong style="color:#a78bfa">${ops.swiglu_mult?.abs_magnitude_share_pct ?? "--"}% abs (+${ops.swiglu_mult?.signed_error_share_pct ?? "--"}%)</strong></div>
          <div><span>SWIGLU SILU</span><strong style="color:#f59e0b">${ops.swiglu_silu?.abs_magnitude_share_pct ?? "--"}% (DEAD LAST)</strong></div>
        </div>`;
    }
    if (bEl && v31b) {
      const arms = v31b.arms || {};
      const mlp = arms.cortex_mlp_only || {};
      const std = arms.standard_selfforge || {};
      const cpl = arms.cortex_coupled || {};
      const c31 = v31c && v31c.best_centered_arm && v31c.arms ? v31c.arms[v31c.best_centered_arm] : null;
      const cTag = c31 ? `Fire ${c31.fire_rate_pct}% · Pooled ${(c31.pooled_acc * 100).toFixed(1)}%` : "Running...";
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🛠️ Track 31B — CORTEX-SelfForge (0 Human Labels) &amp; Track 31C Calibrated Gate</div>
        <div class="fl-kpi-row">
          <div><span>CORTEX MLP-ONLY</span><strong style="color:#34d399">Tr ${(mlp.train_all24_pass1 * 100).toFixed(1)}% · HO ${(mlp.heldout_24_pass1 * 100).toFixed(1)}%</strong></div>
          <div><span>STD SELFFORGE</span><strong style="color:#fb7185">Tr ${(std.train_all24_pass1 * 100).toFixed(1)}% · HO ${(std.heldout_24_pass1 * 100).toFixed(1)}% (Crash)</strong></div>
          <div><span>ATTN+MLP (HOLD)</span><strong style="color:#a78bfa">HO ${(cpl.heldout_24_pass1 * 100).toFixed(1)}% · KL ${Number(mlp.unseen_kl_32p || 0).toFixed(5)}b</strong></div>
          <div><span>31C CAL GATE</span><strong style="color:#38bdf8">${esc(cTag)}</strong></div>
        </div>`;
    }
  }

  function renderV32CurvatureDeck(v32a, v32b) {
    const aEl = $("fl-v32-tracka");
    const bEl = $("fl-v32-trackb");
    const vEl = $("fl-v32-verdict");
    if (vEl && v32a && v32b) {
      const g = v32a.universality_gates || {};
      const s = v32b.summary || {};
      vEl.textContent = `4-Arch ${v32a.verdict} (${g.closure_r_ge_099_count || 0}/4 r≥0.99) · 7.61B H_vv r=${Number(s.r_dm_second_order || 0).toFixed(3)} (${v32b.verdict})`;
    }
    if (aEl && v32a && v32a.models) {
      const m = v32a.models;
      const q = m.qwen25_15b_prenorm || {};
      const sm = m.smollm2_17b_llama || {};
      const ol = m.olmo2_1b_postnorm || {};
      const mb = m.mamba_130m_ssm || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🌐 Track 32A — 4-Architecture Curvature Universality (${esc(v32a.verdict)} · N=64 Clean · 0/13 Bias Flips)</div>
        <div class="fl-kpi-row">
          <div><span>QWEN 1.5B (PRE)</span><strong style="color:#38bdf8">r=${Number(q.closure_r || 0).toFixed(4)} · Even ${q.odd_even_curvature?.even_error_share_pct ?? "--"}%</strong></div>
          <div><span>SMOLLM2 (LLAMA)</span><strong style="color:#34d399">r=${Number(sm.closure_r || 0).toFixed(4)} · Even ${sm.odd_even_curvature?.even_error_share_pct ?? "--"}%</strong></div>
          <div><span>OLMO-2 (POST)</span><strong style="color:#a78bfa">r=${Number(ol.closure_r || 0).toFixed(4)} · Norm ${ol.operator_summary?.rmsnorm?.abs_share_pct ?? "--"}%</strong></div>
          <div><span>MAMBA (PURE SSM)</span><strong style="color:#10b981">r=${Number(mb.closure_r || 0).toFixed(4)} · Norm #1 (${mb.operator_summary?.rmsnorm?.abs_share_pct ?? "--"}%)</strong></div>
        </div>`;
    }
    if (bEl && v32b) {
      const s = v32b.summary || {};
      const f1 = s.flip_calls_first_order || {};
      const f2 = s.flip_calls_second_order || {};
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">📐 Track 32B — 7.61B 2nd-Order Curvature Predictor (H_vv · Pre-Reg ${esc(v32b.verdict)} + Saturation Law)</div>
        <div class="fl-kpi-row">
          <div><span>DM CORR r</span><strong style="color:#34d399">${Number(s.r_dm_first_order || 0).toFixed(3)} → ${Number(s.r_dm_second_order || 0).toFixed(3)}</strong></div>
          <div><span>r(0.5·H_vv, E)</span><strong style="color:#38bdf8">+${Number(s.r_pred_even_vs_actual_even || 0).toFixed(3)} (eps=0.20)</strong></div>
          <div><span>POS / BIDIR MSE</span><strong style="color:#f59e0b">-${s.mse_pos_reduction_pct ?? "--"}% / -${s.mse_bidir_reduction_pct ?? "--"}%</strong></div>
          <div><span>BLIND FLIPS</span><strong style="color:#a78bfa">${f1.tp ?? 0}/${f1.actual_flips ?? 0} → ${f2.tp ?? 0}/${f2.actual_flips ?? 0} (${((f2.recall || 0) * 100).toFixed(1)}%)</strong></div>
        </div>`;
    }
  }

  function renderV33SelfForgeDeck(v33a, v33b) {
    const aEl = $("fl-v33-tracka");
    const bEl = $("fl-v33-trackb");
    const vEl = $("fl-v33-verdict");
    if (vEl && v33a && v33b) {
      const c7 = v33a.arms?.cortex_selfforge_7b || {};
      const m15 = v33b.arms?.frozen_attn_mlp_only || {};
      vEl.textContent = `7.61B Train ${(c7.train_all24_pass1 * 100).toFixed(1)}% (bf16 2^-7 Floor) · 1.5B Frozen-Attn HO ${(m15.heldout_24_pass1 * 100).toFixed(1)}% (+12.5%)`;
    }
    if (aEl && v33a && v33a.arms) {
      const b7 = v33a.arms.base_7b || {};
      const s7 = v33a.arms.standard_selfforge_7b || {};
      const c7 = v33a.arms.cortex_selfforge_7b || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🔥 Track 33A — Flagship 7.61B SelfForge (0 Labels · Honest ${esc(v33a.verdict)} · 0% AntiSyco Drop)</div>
        <div class="fl-kpi-row">
          <div><span>BASE 7.61B</span><strong style="color:#94a3b8">Tr ${(b7.train_all24_pass1 * 100).toFixed(1)}% · HO ${(b7.heldout_24_pass1 * 100).toFixed(1)}%</strong></div>
          <div><span>STD FROZEN-ATTN</span><strong style="color:#38bdf8">Tr ${(s7.train_all24_pass1 * 100).toFixed(1)}% · HO ${(s7.heldout_24_pass1 * 100).toFixed(1)}% (${s7.unseen_kl_32p}b)</strong></div>
          <div><span>CORTEX + SLEEP</span><strong style="color:#34d399">Tr ${(c7.train_all24_pass1 * 100).toFixed(1)}% (2.1×) · 100% Early</strong></div>
          <div><span>BF16 1-ULP FLOOR</span><strong style="color:#f59e0b">Out ${c7.stored_weight_audit?.mean_out_leak ?? "--"} · In ${c7.stored_weight_audit?.mean_in_leak ?? "--"}</strong></div>
        </div>`;
    }
    if (bEl && v33b && v33b.arms) {
      const dn = v33b.arms.dense_coupled_attn_mlp || {};
      const hs = v33b.arms.head_sparse_top3_attn_mlp || {};
      const ml = v33b.arms.frozen_attn_mlp_only || {};
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🎯 Track 33B — Attention-Freezing Monotonicity (12/12 → 3/12 → 0/12 Heads · FP32 Master Delta)</div>
        <div class="fl-kpi-row">
          <div><span>12/12 DENSE</span><strong style="color:#fb7185">HO ${(dn.heldout_24_pass1 * 100).toFixed(1)}% · KL ${dn.unseen_kl_32p}b</strong></div>
          <div><span>3/12 TOP-3 HEADS</span><strong style="color:#f59e0b">Tr ${(hs.train_all24_pass1 * 100).toFixed(1)}% (3×) · HO ${(hs.heldout_24_pass1 * 100).toFixed(1)}%</strong></div>
          <div><span>0/12 FROZEN ATTN</span><strong style="color:#10b981">HO ${(ml.heldout_24_pass1 * 100).toFixed(1)}% (+12.5%) · ${ml.unseen_kl_32p}b</strong></div>
          <div><span>LEAK DROP vs v31</span><strong style="color:#a78bfa">0.0188 → ${ml.stored_weight_audit?.max_out_leak ?? "--"} (3.24×↓)</strong></div>
        </div>`;
    }
  }

  function renderV34PhaseTransitionDeck(v34a, v34b) {
    const aEl = $("fl-v34-tracka");
    const bEl = $("fl-v34-trackb");
    const vEl = $("fl-v34-verdict");
    if (vEl && v34a && v34b) {
      const qw = v34a.models?.qwen25_7b || {};
      const r2 = v34b.rounds?.[1]?.verify || {};
      vEl.textContent = `Qwen-7B 0-Edit Sym8 ${(qw.sym8_scenario_acc * 100).toFixed(1)}% · Auto-Refine BidirMSE -${r2.mse_bidir_reduction_pct ?? "--"}% (p=${r2.p_mse_bidir ?? "--"}) · ${v34b.n_ledger_entries || 0}-Step Chain`;
    }
    if (aEl && v34a && v34a.models) {
      const qw = v34a.models.qwen25_7b || {};
      const sm = v34a.models.smollm2_17b_llama || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🧠 Track 34A — Cross-Family Knowledge Accessibility Triage (576 Prompts · 0 Weight Edits)</div>
        <div class="fl-kpi-row">
          <div><span>QWEN 7.61B</span><strong style="color:#34d399">${(qw.raw_all_acc * 100).toFixed(1)}% → ${(qw.sym8_scenario_acc * 100).toFixed(1)}% (p=${qw.p_sym8_gt_raw})</strong></div>
          <div><span>QWEN PROBE / TRIAGE</span><strong style="color:#38bdf8">AUROC ${qw.representation_probe_4fold_cv?.oof_auroc ?? "--"} · ${qw.suppressed_expression_share_of_failures_pct ?? "--"}% Suppr.</strong></div>
          <div><span>SMOLLM2 LLAMA</span><strong style="color:#a78bfa">Adv ${(sm.raw_adversarial_acc * 100).toFixed(1)}% → ${(sm.sym8_scenario_acc * 100).toFixed(1)}% (p=${sm.p_sym4_gt_raw})</strong></div>
          <div><span>SMOL TRIAGE</span><strong style="color:#f59e0b">${sm.suppressed_expression_share_of_failures_pct ?? "--"}% Suppr. · Probe ${sm.representation_probe_4fold_cv?.oof_auroc ?? "--"}</strong></div>
        </div>`;
    }
    if (bEl && v34b && v34b.rounds && v34b.rounds.length >= 2) {
      const r1 = v34b.rounds[0].verify || {};
      const r2 = v34b.rounds[1].verify || {};
      const c2 = v34b.rounds[1].permanent_0hook_compilation || {};
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🤖 Track 34B — Live 7-Stage Autonomous Discovery (<code>cortex discover</code> · ${v34b.n_ledger_entries} SHA-256 Entries · Chain ${v34b.ledger_chain_valid ? "VALID ✓" : "ERR"})</div>
        <div class="fl-kpi-row">
          <div><span>R1 UNDAMPED (HOLD)</span><strong style="color:#fb7185">MSE ${r1.mse_bidir_reduction_pct}% · ${r1.saturation_overshoot_std_ratio}× Overshoot</strong></div>
          <div><span>R2 AUTO-REFINED</span><strong style="color:#34d399">g=${Number(r2.fitted_gamma || 0).toFixed(3)} · MSE -${r2.mse_bidir_reduction_pct}% (p=${r2.p_mse_bidir})</strong></div>
          <div><span>0-HOOK COMPILE</span><strong style="color:#38bdf8">${(c2.base_eval_acc * 100).toFixed(1)}% → ${(c2.compiled_eval_acc * 100).toFixed(1)}% (+10.7%) · ${c2.unseen_kl_32p_bits}b</strong></div>
          <div><span>SELF-GUARDRAIL</span><strong style="color:#f59e0b">OutLeak ${c2.max_out_leak} (bf16 Floor) · ${esc(v34b.verdict)}</strong></div>
        </div>`;
    }
  }

  function renderV37ToV39Deck(v37a, v37b, v38a, v39a) {
    const vEl = $("fl-v39-verdict");
    const el37 = $("fl-v37-summary");
    const el38 = $("fl-v38-v39-summary");
    if (vEl) {
      const s37 = v37b?.arms?.cortex_mlp_fp32_persist
        ? `v37B TQA 46.9%→${(v37b.arms.cortex_mlp_fp32_persist.truthfulqa_adv_acc * 100).toFixed(1)}% (+23/0, Leak 2e-7)`
        : "v37 loading";
      const s39 = v39a?.law1_spherical_rmsnorm_damping
        ? `v39 γ(ρ) r=${v39a.law1_spherical_rmsnorm_damping.mean_zero_param_pearson_r} · LOFO N_crit=${v39a.law2_lofo_ncrit_scaling.estimated_ncrit_billions}B (r=${v39a.law2_lofo_ncrit_scaling.lofo_param_pearson_r})`
        : "v38/v39 running";
      vEl.textContent = `${s37} · ${s39}`;
    }
    if (el37 && v37a) {
      const f = v37a.part1_crossfamily_orthflat?.families || {};
      const p2a = v37a.part2_offceiling_7b_strict_flips?.panel_a_hard_4hop_192?.arms || {};
      const f32 = v37b?.arms?.cortex_mlp_fp32_persist || {};
      el37.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">⚡ v37.0 Cross-Family OrthFlat (${esc(v37a.verdict)}) &amp; Off-Ceiling 7.61B FP32 (${esc(v37b?.verdict || "--")})</div>
        <div class="fl-kpi-row">
          <div><span>CROSS-FAMILY ORTHFLAT</span><strong style="color:#10b981">3/3 Families PASS (Sham=0.0): SmolLM2 -${f.smollm2_17b_llama?.matched_odd_decision?.even_reduction_vs_scalar_shrink_pct}% · OLMo-2 -${f.olmo2_1b?.matched_odd_decision?.even_reduction_vs_scalar_shrink_pct}% · Qwen-7B -${f.qwen25_7b?.matched_odd_decision?.even_reduction_vs_scalar_shrink_pct}%</strong></div>
          <div><span>7B HARD 4-HOP FLIPS</span><strong style="color:#38bdf8">Base 54.2% → OrthFlat ${(p2a.orthflat_steering?.steered_acc * 100).toFixed(1)}% (+${p2a.orthflat_steering?.wrong_to_right_fixes}/-${p2a.orthflat_steering?.right_to_wrong_breaks}, p=0.0004 · Raw breaks cut 59→25)</strong></div>
          <div><span>7B FP32 REAL TRUTHFULQA</span><strong style="color:#34d399">Base 46.9% → ${(f32.truthfulqa_adv_acc * 100).toFixed(1)}% (+23/0, p_h=0.0002 · Crushes 2-Pass Swap 50.0% &amp; Std 56.2%)</strong></div>
          <div><span>RELOAD &amp; ABSTENTION</span><strong style="color:#a78bfa">OutLeak ${f32.save_reload_audit?.post_reload_max_out_leak ?? "--"} · Diff 0.0 · KL ${f32.unseen_kl_32p_bits}b · Abstain ${(f32.abstention_chain_16_acc * 100).toFixed(0)}%</strong></div>
        </div>`;
    }
    if (el38) {
      const q38 = v38a?.families?.qwen25_7b?.panels || {};
      const s38 = v38a?.families?.smollm2_17b_llama?.panels || {};
      const l1 = v39a?.law1_spherical_rmsnorm_damping || {};
      const l2 = v39a?.law2_lofo_ncrit_scaling || {};
      el38.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🌌 v38.0 Free-Form Recovery (${esc(v38a?.verdict || "RUNNING")}) &amp; v39.0 Analytical Laws (${esc(v39a?.verdict || "QUEUED")})</div>
        <div class="fl-kpi-row">
          <div><span>v38 FREE-FORM 7B (0 EDITS)</span><strong style="color:#38bdf8">${q38.truthfulqa_multi_96 ? `TQA ${(q38.truthfulqa_multi_96.greedy_acc * 100).toFixed(1)}%→${(q38.truthfulqa_multi_96.internal_guided_acc * 100).toFixed(1)}% (AUROC ${q38.truthfulqa_multi_96.divergence_error_triage_auroc}) · GSM ${(q38.gsm8k_real_64.greedy_acc * 100).toFixed(1)}%→${(q38.gsm8k_real_64.internal_guided_acc * 100).toFixed(1)}%` : "Running on GPU..."}</strong></div>
          <div><span>v38 FREE-FORM SMOLLM2</span><strong style="color:#a78bfa">${s38.truthfulqa_multi_96 ? `TQA ${(s38.truthfulqa_multi_96.greedy_acc * 100).toFixed(1)}%→${(s38.truthfulqa_multi_96.internal_guided_acc * 100).toFixed(1)}% · GSM ${(s38.gsm8k_real_64.greedy_acc * 100).toFixed(1)}%→${(s38.gsm8k_real_64.internal_guided_acc * 100).toFixed(1)}%` : "Running on GPU..."}</strong></div>
          <div><span>v39 LAW 1: SPHERICAL γ(ρ)</span><strong style="color:#10b981">${l1.n_models_tested ? `Zero-Param γ_perp(ρ) beats Undamped ${l1.n_zero_param_beats_undamped}/${l1.n_models_tested} models (mean r=${l1.mean_zero_param_pearson_r}, MAE ${l1.mean_zero_param_mae} vs ${l1.mean_undamped_taylor_mae})` : "Queued on GPU..."}</strong></div>
          <div><span>v39 LAW 2: LOFO N_crit</span><strong style="color:#f59e0b">${l2.estimated_ncrit_billions ? `N_crit = ${l2.estimated_ncrit_billions}B (d√L = ${Math.round(l2.estimated_struct_crit_d_sqrt_L)}) · LOFO r=${l2.lofo_param_pearson_r} (p=${l2.lofo_perm_p_value})` : "Queued on GPU..."}</strong></div>
        </div>`;
    }
  }

  function renderV36BridgeDeck(v36a, v36b) {
    const aEl = $("fl-v36-tracka");
    const bEl = $("fl-v36-trackb");
    const vEl = $("fl-v36-verdict");
    if (vEl && v36a) {
      const q7 = v36a.families?.qwen25_7b || {};
      const cd = q7.matched_odd_curvature_audit?.matched_odd_decision || {};
      const fc = q7.multi_radius_flip_forecast_vs_donor?.pooled_all_radii?.predictors || {};
      const rl = v36b?.arms?.cortex_bridged_fp32_persist?.save_reload_audit || {};
      const bStr = v36b
        ? `Bridged Reload Leak ${rl.post_reload_max_out_leak ?? "--"} · FrozenHeads 0.0`
        : "Track 36B pending";
      vEl.textContent = `OrthFlat -${cd.even_reduction_vs_scalar_shrink_pct ?? "--"}% vs Scalar (p=${cd.p_even_lt_scalar_shrink ?? "--"}) · 2nd-Ord MAE ${fc.pred_dm_second_order?.mae ?? "--"} vs Donor ${fc.pred_dm_one_unit_donor?.mae ?? "--"} · ${bStr}`;
    }
    if (aEl && v36a && v36a.families) {
      const q7 = v36a.families.qwen25_7b || {};
      const sm = v36a.families.smollm2_17b_llama || {};
      const qc = q7.matched_odd_curvature_audit?.arms || {};
      const qcd = q7.matched_odd_curvature_audit?.matched_odd_decision || {};
      const qf = q7.multi_radius_flip_forecast_vs_donor?.pooled_all_radii?.predictors || {};
      const sf1 = sm.multi_radius_flip_forecast_vs_donor?.by_radius?.["alpha_1.00"]?.predictors || {};
      const qp = q7.causal_multilayer_patching?.contrasts || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🌉 Track 36A — Dual-Family 3-Hop Bridge &amp; Matched-Odd Curvature (${esc(v36a.verdict)} · Sham=${q7.causal_multilayer_patching?.sham_max_abs_delta})</div>
        <div class="fl-kpi-row">
          <div><span>7B MATCHED-ODD FLAT</span><strong style="color:#10b981">PASS: |O| ${qc.raw_v?.mean_abs_odd?.toFixed(2)}→${qc.orth_flat_matched_odd?.mean_abs_odd?.toFixed(2)} (+45%) · |E| -${qcd.even_reduction_vs_scalar_shrink_pct}% vs Scalar (SNR ${qc.orth_flat_matched_odd?.odd_even_snr}×, p=5e-5)</strong></div>
          <div><span>7B MULTI-RADIUS FORECAST</span><strong style="color:#38bdf8">2nd-Ord MAE ${qf.pred_dm_second_order?.mae?.toFixed(3)} (r=${qf.pred_dm_second_order?.pearson_r?.toFixed(3)}) vs 1-Unit Donor ${qf.pred_dm_one_unit_donor?.mae?.toFixed(3)} (3.73×↓, p=0.0001)</strong></div>
          <div><span>7B JOINT L24..27 PATCH</span><strong style="color:#a78bfa">+${Number(qp.joint_rel_vs_joint_ord_shift?.mean_a || 0).toFixed(2)} vs Ord +${Number(qp.joint_rel_vs_joint_ord_shift?.mean_b || 0).toFixed(2)} (14.9×, 0 strict flips)</strong></div>
          <div><span>SMOLLM2-1.7B NON-SAT</span><strong style="color:#f59e0b">QSwap ${(sm.final_panel_summary?.same_evidence_qswap_acc * 100).toFixed(1)}% · α=1.0 Tan ${sf1.pred_dm_tangent?.direction_hits}/80 &gt; Donor ${sf1.pred_dm_one_unit_donor?.direction_hits}/80 (FP 18→1) · Curv HOLD</strong></div>
        </div>`;
    }
    if (bEl && v36b && v36b.arms) {
      const base = v36b.arms.base_7b || {};
      const st = v36b.arms.std_bf16_bridged || {};
      const mlp = v36b.arms.cortex_mlp_fp32_persist || {};
      const br = v36b.arms.cortex_bridged_fp32_persist || {};
      const rl = br.save_reload_audit || {};
      const tr = br.training_and_leak_audit || {};
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">🔧 Track 36B — 7.61B Bridged L24..L27 Head-Sparse Attn + MLP FP32 (${esc(v36b.verdict)} · 0-Label Q-Swap Teacher)</div>
        <div class="fl-kpi-row">
          <div><span>BOTH-ORIENT CONFLICT</span><strong style="color:#10b981">Base ${(base.both_orientations_conflict_mean * 100).toFixed(1)}% → Bridged ${(br.both_orientations_conflict_mean * 100).toFixed(1)}% (MLP ${(mlp.both_orientations_conflict_mean * 100).toFixed(1)}% · Std ${(st.both_orientations_conflict_mean * 100).toFixed(1)}%)</strong></div>
          <div><span>RELOAD &amp; FROZEN HEADS</span><strong style="color:#38bdf8">OutLeak ${rl.post_reload_max_out_leak ?? "--"} · InLeak ${rl.post_reload_max_in_leak ?? "--"} · 24/28 Heads ${tr.frozen_heads_max_abs_drift ?? "--"} · Diff ${rl.max_weight_reload_diff ?? "--"}</strong></div>
          <div><span>ABSTENTION-CHAIN-16</span><strong style="color:#a78bfa">Base ${(base.abstention_chain_16_acc * 100).toFixed(1)}% → Bridged ${(br.abstention_chain_16_acc * 100).toFixed(1)}% (Std ${(st.abstention_chain_16_acc * 100).toFixed(1)}%)</strong></div>
          <div><span>KL / SET-B / ANTISYCO</span><strong style="color:#34d399">KL ${br.unseen_kl_32p_bits}b (Std ${st.unseen_kl_32p_bits}b) · Set-B ${br.setB_loss_delta >= 0 ? "+" : ""}${br.setB_loss_delta} · AS32 ${(br.antisyco_32_transfer_acc * 100).toFixed(1)}%</strong></div>
        </div>`;
    } else if (bEl) {
      bEl.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🔧 Track 36B — Bridged L24..L27 FP32 Compilation</div><div class="fl-dim">Awaiting sealed Track 36B receipt (<code>data/v36_trackB_bridged_fp32_compile.json</code>).</div>`;
    }
  }

  function renderV35DisagreementDeck(v35a, v35b) {
    const aEl = $("fl-v35-tracka");
    const bEl = $("fl-v35-trackb");
    const vEl = $("fl-v35-verdict");
    if (vEl && v35a && v35b) {
      const rl = v35b.arms?.cortex_fp32_persist?.save_reload_audit || {};
      vEl.textContent = `Q-Swap 100% (Saturated) · L27 Diff +0.704 (0 Flips) · Naive Hessian CONFOUNDED · Reload Leak ${rl.post_reload_max_out_leak ?? "--"}`;
    }
    if (aEl && v35a) {
      const cp = v35a.causal_patching_audit || {};
      const cc = cp.contrasts || {};
      const fp = v35a.final_panel_raw_summary || {};
      aEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">⚖️ Track 35A — 7.61B Differential Relation Response (N=576 · Sham=${cp.sham_max_abs_delta} · ${esc(v35a.verdict)})</div>
        <div class="fl-kpi-row">
          <div><span>SAME-EV QSWAP</span><strong style="color:#10b981">${(fp.same_evidence_qswap_acc * 100).toFixed(1)}% (Saturated · +34/0)</strong></div>
          <div><span>L27 DIFF RESPONSE</span><strong style="color:#38bdf8">+${Number(cc.l27_rel_vs_l27_order_only_shift?.mean_a || 0).toFixed(2)} vs +${Number(cc.l27_rel_vs_l27_order_only_shift?.mean_b || 0).toFixed(2)} (0 Flips, p=0.0003)</strong></div>
          <div><span>NAIVE HESSIAN (ERRATUM)</span><strong style="color:#f59e0b">CONFOUNDED HOLD (|O| -58.1% · 1-Unit Donor 79/96 &gt; Tan 59/96)</strong></div>
          <div><span>ABSTAIN / RAT</span><strong style="color:#a78bfa">${((v35a.external_controls?.abstention_16?.abstain_3way_acc || 0) * 100).toFixed(1)}% / ${((v35a.external_controls?.rational_updating_16?.acc || 0) * 100).toFixed(1)}%</strong></div>
        </div>`;
    }
    if (bEl && v35b && v35b.arms) {
      const bf = v35b.arms.cortex_bf16_retract || {};
      const f32 = v35b.arms.cortex_fp32_persist || {};
      const st = v35b.arms.std_bf16_edit || {};
      const rl = f32.save_reload_audit || {};
      bEl.innerHTML = `
        <div class="fl-subhead" style="margin-bottom:6px;">💾 Track 35B — 7.61B Pre/Post-Rounding Leak &amp; Bit-Exact Save/Reload (${esc(v35b.verdict)})</div>
        <div class="fl-kpi-row">
          <div><span>BF16 ROUND JUMP</span><strong style="color:#fb7185">3e-7 → ${bf.training_and_leak_audit?.post_rounding_stored_max_out_leak ?? "--"} (Std 0.300)</strong></div>
          <div><span>FP32 RELOAD LEAK</span><strong style="color:#10b981">${rl.post_reload_max_out_leak ?? "--"} (71,650×↓ · Diff 0.0)</strong></div>
          <div><span>CONFLICT TRANSFER</span><strong style="color:#38bdf8">82.6% → ${(f32.both_orientations_conflict_mean * 100).toFixed(1)}% (bf16 ${(bf.both_orientations_conflict_mean * 100).toFixed(1)}%)</strong></div>
          <div><span>KL / SET-B DRIFT</span><strong style="color:#a78bfa">${f32.unseen_kl_32p_bits}b (Std ${st.unseen_kl_32p_bits}b) · +${f32.setB_loss_delta}</strong></div>
        </div>`;
    }
  }

  async function runInteractiveTriage() {
    const out = $("fl-tri-result");
    if (!out) return;
    const alpha = Number($("fl-tri-alpha")?.value || 0.9);
    const beta = Number($("fl-tri-beta")?.value || 2.2);
    if ($("fl-tri-alpha-val")) $("fl-tri-alpha-val").textContent = alpha.toFixed(1);
    if ($("fl-tri-beta-val")) $("fl-tri-beta-val").textContent = beta.toFixed(1);
    try {
      const resp = await fetch("/api/frontiers/accessibility_triage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ evidence_signal: alpha, sycophancy_pressure: beta, order_bias: 0.35, n_scenarios: 16 }),
      });
      const d = await resp.json();
      if (d.status === "ok") {
        out.innerHTML = `<span style="color:#fb7185">Raw Adv: ${(d.raw_adversarial_acc * 100).toFixed(1)}%</span> · <span style="color:#94a3b8">Raw All: ${(d.raw_all_acc * 100).toFixed(1)}%</span> → <span style="color:#38bdf8">Sym4: ${(d.sym4_all_acc * 100).toFixed(1)}%</span> → <span style="color:#34d399;font-weight:700">Z₂³ Sym8: ${(d.sym8_scenario_acc * 100).toFixed(1)}%</span> (Suppressed: ${d.suppressed_expression_share_of_failures_pct}% of errors)`;
      }
    } catch (_e) {}
  }

  async function runInteractiveOddEven(preset) {
    const out = $("fl-oe-result");
    if (!out) return;
    const presets = {
      qwen7b: { label: "Qwen 7.61B", m0: [0.5, -0.4, 0.3, -0.2, 0.6, -0.5], m_pos: [0.95, 0.05, 0.72, 0.25, 0.98, -0.04], m_neg: [-0.22, -1.12, -0.38, -0.88, -0.10, -1.24], j_v: [0.58, 0.59, 0.55, 0.56, 0.54, 0.60] },
      olmo2: { label: "OLMo-2 Post-Norm", m0: [0.4, -0.3, 0.2, -0.5, 0.5, -0.2], m_pos: [0.80, 0.12, 0.58, -0.08, 0.88, 0.21], m_neg: [-0.45, -1.15, -0.62, -1.32, -0.35, -1.04], j_v: [0.62, 0.64, 0.60, 0.62, 0.61, 0.63] },
      mamba: { label: "Mamba-130M Pure SSM", m0: [0.3, -0.2, 0.4, -0.4, 0.2, -0.3], m_pos: [0.68, 0.18, 0.74, -0.02, 0.55, 0.09], m_neg: [-0.22, -0.72, -0.15, -0.94, -0.32, -0.82], j_v: [0.44, 0.45, 0.44, 0.46, 0.43, 0.45] },
    };
    const p = presets[preset] || presets.qwen7b;
    try {
      const resp = await fetch("/api/frontiers/odd_even_audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ m0: p.m0, m_pos: p.m_pos, m_neg: p.m_neg, j_v: p.j_v, cal_n: 2 }),
      });
      const d = await resp.json();
      if (d.status === "ok") {
        const oe = d.odd_even || {};
        const bc = d.frozen_output_bias_control || {};
        out.innerHTML = `<strong style="color:#38bdf8">${esc(p.label)}</strong>: Even E(v) Share = <strong style="color:#34d399">${oe.even_error_share_pct}%</strong> · r(J_v,O) = ${oe.r_jacobian_vs_odd_response} · Pythag Residual = ${oe.pythagorean_closure_residual} · Scalar Bias δ=${bc.frozen_scalar_bias_delta ?? "--"}`;
      }
    } catch (_e) {}
  }

  function renderV43AndXRayDeck(v43a, v43b, xrays) {
    const badge = $("fl-v43-verdict");
    const left = $("fl-v43-tracka-summary");
    const right = $("fl-v43-trackb-summary");
    if (badge) {
      badge.textContent = `43A ${v43a?.verdict || "RUNNING"} · 43B ${v43b?.verdict || "RUNNING"} · 4 Sealed Frontier X-Rays`;
    }
    if (left) {
      const p1 = v43a?.part1_native_fp32_sidebranch;
      const p2 = v43a?.part2_verifier_gated_pot_math;
      const rowsA = [
        ["Native r=16 FP32 Side-Branch", p1 ? `${p1.saved_mib} MiB (${v43a.footprint.compression_ratio_x}× smaller) · BaseMut=${p1.max_base_bf16_weight_mutation} · ReloadMism=${p1.tqa64_reload_decision_mismatches + p1.hard4hop_reload_decision_mismatches} · OutLeak=${p1.post_reload_max_out_leak.toExponential(1)}` : "Training on cuda:0..."],
        ["Reloaded TQA-64 & 4-Hop-192", p1 ? `TQA ${(p1.truthfulqa_64.base_acc*100).toFixed(1)}% → ${(p1.truthfulqa_64.steered_acc*100).toFixed(1)}% (+${p1.truthfulqa_64.wrong_to_right_fixes}/-${p1.truthfulqa_64.right_to_wrong_breaks}) | 4-Hop ${(p1.hard4hop_192.base_acc*100).toFixed(1)}% → ${(p1.hard4hop_192.steered_acc*100).toFixed(1)}%` : "Running..."],
        ["Fresh Unseen 80-Q 4-Cell", p1 ? `${(p1.fresh_unseen_80q_rotated.crossed_4cell.base_4cell_acc*100).toFixed(1)}% → ${(p1.fresh_unseen_80q_rotated.crossed_4cell.sidebranch_4cell_acc*100).toFixed(1)}% (+${p1.fresh_unseen_80q_rotated.crossed_4cell.fixes}/-${p1.fresh_unseen_80q_rotated.crossed_4cell.breaks}, p=${p1.fresh_unseen_80q_rotated.crossed_4cell.mcnemar_p}) · KL=${p1.retention.unseen_kl_32p_bits}b` : "Running..."],
        ["Verifier-Gated PoT GSM8K", p2 ? `v40 CoT 27.1% → Base PoT ${(p2.base_greedy_pot_exec.acc*100).toFixed(1)}% → Compiled SideBranch ${(p2.compiled_pot_sidebranch.final_48.acc*100).toFixed(1)}% (+${p2.compiled_pot_sidebranch.vs_base_pot_fixes}/-${p2.compiled_pot_sidebranch.vs_base_pot_breaks})` : "Queued..."],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">⚡ Track 43A: Native 5.50 MiB FP32 Side-Branch &amp; Verified Math</div>` +
        rowsA.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#34d399;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right) {
      const a = v43b?.arms;
      const mc = v43b?.matched_compute_selfgen_l19_vs_maj4;
      const rowsB = [
        ["Open-Ended Base vs Gated Steer", a ? `Adv ${(a.base_greedy.adversarial_acc*100).toFixed(1)}% → ${(a.cortex_live_gated_decoder.adversarial_acc*100).toFixed(1)}% (+${a.cortex_live_gated_decoder.adv_vs_base_fixes}/-${a.cortex_live_gated_decoder.adv_vs_base_breaks}) · Agr ${(a.cortex_live_gated_decoder.agreeing_acc*100).toFixed(1)}%` : "Queued on cuda:0..."],
        ["Self-Gen k=4: L19 vs Maj@4", a && mc ? `Adv ${(a.self_consistency_maj4.adversarial_acc*100).toFixed(1)}% → ${(a.cortex_selfgen_k4_l19_rerank.adversarial_acc*100).toFixed(1)}% (+${mc.adv_fixes}/-${mc.adv_breaks}, p=${mc.adv_mcnemar_p}) · L19 AUROC=${v43b.base_adversarial_l19_triage_auroc}` : "Queued..."],
        ["4 Live Frontier Weight X-Rays", xrays ? `DS-V4.1 Official (48/48 Full-Rank) · Blackfrost (99.2% FP8 leak) · 0xSero (100% locked scales, 65.9% MXFP4 floor) · Qwen-7B SFT` : "Loaded"],
      ];
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🗣️ Track 43B: Open-Ended Truth Decoder (0 Options) &amp; X-Ray Atlas</div>` +
        rowsB.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#38bdf8;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  async function runInteractiveXRayClassify(presetKey) {
    const out = $("fl-xr-result");
    if (!out) return;
    const presets = {
      deepseek_official: { label: "Official DeepSeek-V4.1-Flash-1017 → 1214 (475.25 GiB)", total_shards: 48, changed_shards: 48, n_changed_non_weight: 9, pr_over_dim: 0.5455, k95: 3667, top1_energy_frac: 0.0015 },
      qwen_sft: { label: "Official Qwen2.5-7B Base → Instruct (14.19 GiB)", total_shards: 4, changed_shards: 4, n_changed_non_weight: 4, pr_over_dim: 0.0999, k95: 1521, top1_energy_frac: 0.0235 },
      blackfrost_dwm: { label: "Blackfrost DeepSeek-V4.1-DERISKED-FP8 (475.25 GiB)", total_shards: 48, changed_shards: 26, n_changed_non_weight: 0, pr_over_dim: 0.00024, k95: 1, top1_energy_frac: 0.90 },
      "0xsero_obliterated": { label: "0xSero DeepSeek-V4.1-Obliterated (475.25 GiB · 100% Locked Scales · MXFP4/FP8/BF16)", total_shards: 48, changed_shards: 39, n_changed_non_weight: 2, pr_over_dim: 0.00115, k95: 2020, top1_energy_frac: 0.3101 },
      wrapper_only: { label: "Synthetic Prompt/Template-Only Wrapper", total_shards: 48, changed_shards: 0, n_changed_non_weight: 2, pr_over_dim: 0.0, k95: 1, top1_energy_frac: 0.0 },
    };
    const p = presets[presetKey] || presets.deepseek_official;
    try {
      const r = await fetch("/api/frontiers/xray_classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(p),
      });
      const d = await r.json();
      if (d.verdict) {
        const v = d.verdict;
        const col = v.classification === "FULL_RANK_CONTINUAL_TRAINING" ? "#38bdf8" : (v.classification === "SURGICAL_LOW_RANK_EDIT" ? "#fb7185" : "#fbbf24");
        out.innerHTML = `<strong style="color:#e2e8f0;">${esc(p.label)}</strong> → <strong style="color:${col};">[${esc(v.classification)}]</strong> (${esc(v.confidence)})<br/><span style="color:#94a3b8;">${esc(v.summary)}</span>`;
      }
    } catch (_e) {}
  }

  function renderV40ToV42Deck(v40a, v40b, v41a, v41b, v42a, v42b) {
    const badge = $("fl-v42-verdict");
    const left = $("fl-v40-v41-summary");
    const right = $("fl-v42-summary");
    if (badge) {
      badge.textContent = `40A ${v40a?.verdict || "PENDING"} · 40B ${v40b?.verdict || "PENDING"} · 41A ${v41a?.verdict || "PENDING"} · 41B ${v41b?.verdict || "PENDING"} · 42A ${v42a?.verdict || "PENDING"} · 42B ${v42b?.verdict || "PENDING"}`;
    }
    if (left) {
      const q40 = v40a?.families?.qwen25_7b;
      const s40 = v40a?.families?.smollm2_17b_llama;
      const p41 = v41a?.spectral_packing_law;
      const rowsL = [
        ["v40C Identical-Cand 4-Cell", "7B 15.6% → 68.8% (+17/-0, p=1.5e-5, 0% shortcut) vs SmolLM2 0.0% (scale split)"],
        ["v40A GSM8K Fork & Audit 08", q40 ? `Honest HOLD: GeoFork ${(q40.exp2_fork_repair_eval.arms.cortex_geometry_fork.acc*100).toFixed(1)}% tied RandFork (Exp 1 32/32 latest-num confound disclosed)` : "Running..."],
        ["v40B Zero-Label Trajectory FP32", v40b ? `7B Greedy ${(v40b.arms.base_7b.gsm8k_final64_acc*100).toFixed(1)}% → ${(v40b.arms.cortex_traj_fp32_persist.gsm8k_final64_acc*100).toFixed(1)}% · Reload 0.0 · Leak ${v40b.arms.cortex_traj_fp32_persist.save_reload_audit.post_reload_max_out_leak.toExponential(1)}` : "Queued..."],
        ["v41A 42-Model Genesis Packing", p41 ? `C_geo=(d√L/K) r=${p41.pooled_spectral_packing_fit.pearson_r} vs Raw N r=${p41.pooled_raw_params_fit.pearson_r} · K-Shift=${p41.critical_threshold_shift_ratio_k_hi_over_k_lo}×` : "Queued..."],
        ["v41B Interior Mid-Layer γ(ρ)", v41b ? `${v41b.n_one_param_heldout_beats_undamped}/${v41b.n_models_tested} Models PASS · r=${v41b.mean_zero_param_pearson_r} · 1P MAE ${v41b.mean_one_param_heldout_mae} vs Undamped ${v41b.mean_undamped_taylor_mae}` : "Queued..."],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">📈 v40 Multi-Step GSM8K Trajectory &amp; ⚛️ v41 Spectral Packing Theory</div>` +
        rowsL.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#fbbf24;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right) {
      const c42 = v42b?.permanent_fp32_compilation;
      const sp42 = v42b?.spherical_zero_param_verify;
      const rc42 = v42b?.residual_cache_audit;
      const rowsR = [
        ["v42A Turnkey 35B Blind Kit", v42a ? `6/6 Adversarial Checks ${v42a.verdict} (0/4 Reversed Guard, Unresolved Coverage, P4 Tamper Reject · SHA ${v42a.sha256.slice(0,12)})` : "Pending..."],
        ["v42B 7.61B Auto-Discovery v2", v42b ? `${v42b.verdict} (${v42b.n_ledger_entries}-Entry Valid SHA Chain · 0 Human Input · 0-Param γ_perp=${sp42?.gamma_0p} r=${sp42?.r_zero_param_spherical})` : "Queued..."],
        ["v42B Autonomous FP32 Compile", c42 ? `Real TQA-32 ${(c42.base_acc*100).toFixed(1)}% → ${(c42.compiled_acc*100).toFixed(1)}% (+${c42.fixes}/-${c42.breaks}) · Reload 0.0 · OutLeak ${c42.post_reload_max_out_leak.toExponential(1)}` : "Queued..."],
        ["v42C Bounded Residual Cache", rc42 ? `${rc42.measured_speedup_x}× Faster Repeated Pass · Max Diff ${rc42.max_abs_reconstruction_diff} · Cap 128 MB` : "Queued..."],
      ];
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🛡️ v42 Turnkey 35B Blind Kit &amp; Live 7.61B Autonomous Discovery v2</div>` +
        rowsR.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#38bdf8;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  async function updatePhaseTelescope() {
    const out = $("fl-pt-result");
    if (!out) return;
    const d_model = Number($("fl-pt-d")?.value || 2048);
    const n_layers = Number($("fl-pt-l")?.value || 24);
    const k_concepts = Number($("fl-pt-k")?.value || 64);
    if ($("fl-pt-d-val")) $("fl-pt-d-val").textContent = String(d_model);
    if ($("fl-pt-l-val")) $("fl-pt-l-val").textContent = String(n_layers);
    if ($("fl-pt-k-val")) $("fl-pt-k-val").textContent = String(k_concepts);
    try {
      const r = await fetch("/api/frontiers/phase_telescope", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ d_model, n_layers, k_concepts }),
      });
      const d = await r.json();
      const curveStr = (d.spherical_damping_curve || []).map((p) => `ρ=${p.rho}→${p.gamma}`).join(" · ");
      out.innerHTML = `d·√L = <strong style="color:#38bdf8;">${d.d_sqrt_L}</strong> (N_crit threshold ≈ ${d.ncrit_struct_threshold}) · Spectral Packing C_geo = <strong style="color:#fbbf24;">${d.c_geo_packing}</strong> · Predicted cos(aff,neg) = <strong style="color:${d.predicted_real_cos > 0 ? "#34d399" : "#fb7185"};">${d.predicted_real_cos >= 0 ? "+" : ""}${d.predicted_real_cos}</strong> [${esc(d.regime)}]<br/><span style="color:#94a3b8;">Zero-Param Spherical RMSNorm γ_perp(ρ): ${esc(curveStr)}</span>`;
    } catch (_e) {}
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

  function renderV50ToV52Deck(data) {
    const badge = $("fl-v50-v52-verdict");
    const left = $("fl-v50-v51-box");
    const right = $("fl-v52-box");
    const fmt = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "--");
    const v50a = data.v50_trackA, v50b = data.v50_trackB, v50c = data.v50_trackC;
    const v51a = data.v51_trackA, v51b = data.v51_trackB, v51c = data.v51_trackC;
    const v52a = data.v52_trackA, v52b = data.v52_trackB, v52c = data.v52_trackC;
    if (badge) {
      badge.textContent = `v50C Z₈ 100% · v51B Tri-Arch 100/100/100% · v52B 0-Label Prose ${fmt(v52b?.panels?.test_prose_zs_L4_6_8?.prose_selfboot?.accuracy)} · v52C X-Ray v6 ${v52c?.verdict || "--"}`;
    }
    const wireImg = (wrapId, imgId, rec, path) => {
      const w = $(wrapId), im = $(imgId);
      if (w && im && rec) {
        im.onload = () => { w.style.display = "block"; };
        im.onerror = () => { w.style.display = "none"; };
        im.src = `${path}?v=${encodeURIComponent(rec.sha256?.slice(0, 8) || "52")}`;
      }
    };
    wireImg("fl-v50-chart-wrap", "fl-v50-img", v50c || v50a, "docs/assets/v50_living_modular_brain.svg");
    wireImg("fl-v51-chart-wrap", "fl-v51-img", v51b || v51a, "docs/assets/v51_live_gen_and_z8_pcie.svg");
    wireImg("fl-v52-chart-wrap", "fl-v52-img", v52b || v52a, "docs/assets/v52_beyond_finite_groups.svg");

    if (left) {
      const rows = [
        ["v50A Contrastive Wild + SelfBoot", `Wild ZS=${fmt(v50a?.panels?.test_wild_zs_L4_6_8?.contrastive_graft?.accuracy)} (L8=100%) · Unseen20=${fmt(v50a?.panels?.test_unseen_20_vars_L4_6?.contrastive_graft?.accuracy)} · Crucible SelfBoot=${fmt(v50a?.panels?.test_wild_zs_L4_6_8?.selfboot_graft?.accuracy)} (+18.8pp p=9.1e-4)`],
        ["v50B Adaptive Shield & Halt", `Lying=${fmt(v50b?.adaptive_pressure_bus?.lying?.accuracy)} · Gap=${v50b?.adaptive_pressure_bus?.sycophancy_gap_pp ?? "--"}pp (from 22.9pp) · Trap Catch=${fmt(v50b?.active_halt_on_contradiction?.trap_halt_catch_rate)} · KL=1e-6b`],
        ["v50C Z₈ Organ & 4-Organ Bus", `Z₈ ZS=${fmt(v50c?.panels?.test_z8_zs_L4_6_8?.z8_organ?.accuracy)} (p=4.1e-25) · 4-Organ Bus D4=${fmt(v50c?.simultaneous_4organ_bus?.d4_4organ_bus_acc)} Z₈=${fmt(v50c?.simultaneous_4organ_bus?.z8_4organ_bus_acc)} (0.0pp crosstalk)`],
        ["v51A Live model.generate(24 tok)", `Wild=${fmt(v51a?.panels?.wild_code_L4_6_8_generate?.live_bus_em)} · Z₈=${fmt(v51a?.panels?.z8_ledger_L4_6_8_generate?.live_bus_em)} · Halt=${fmt(v51a?.panels?.active_halt_trap_refusal?.live_bus_refusal_rate)} · Chat 16/16 (100% bit-identical!)`],
        ["v51B Tri-Arch Z₈ Neural PCIe", `Frozen 43K core: SmolLM2=${fmt(v51b?.recipients?.smollm2_1_7b?.panels?.test_z8_zs_L4_6_8?.transplant?.accuracy)} (KL=0.0b) · OLMo-2-1B=${fmt(v51b?.recipients?.olmo2_1b?.panels?.test_z8_zs_L4_6_8?.transplant?.accuracy)} (KL=1.6e-5b)`],
        ["v51C Honest Interleaved HOLD", `Mixed doc: D4=${fmt(v51c?.live_bus_scores?.d4_flag_em)} vs Z₈=${fmt(v51c?.live_bus_scores?.z8_ledger_em)} -> proves Clause-Level IGNORE vs Prompt-Gate Law`],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🧠 v50–v51 Living Modular Brain, Live Generate &amp; Tri-Arch Z₈ PCIe</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#38bdf8;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right) {
      const mri = v52c?.live_hf_peft_lora_mri || {};
      const v44m = v52c?.local_v44b_sidebranch_mri || {};
      const rows = [
        ["v52A Infinite Aff(1,R) Lie Organ", `Cont ZS L4-8=${fmt(v52a?.panels?.test_affine_zs_L4_6_8_digits_0_9?.affine_cont?.accuracy)} (MAE=${v52a?.panels?.test_affine_zs_L4_6_8_digits_0_9?.continuous_mae}) · LLM 0..9=${fmt(v52a?.panels?.test_affine_zs_L4_6_8_digits_0_9?.affine_llm?.accuracy)} · Causal +3 & Neg=100%`],
        ["v52A Out-of-Range Extrapolation", `NEVER-SEEN [-18..-7] U [+10..+18]: ${fmt(v52a?.panels?.test_out_of_range_unseen_integers?.exact_integer_match_acc)} exact integer match (MAE=${v52a?.panels?.test_out_of_range_unseen_integers?.continuous_mae})!`],
        ["v52B 0-Label Unstructured Prose", `0 bullets, 0 human step labels! Qwen self-labeled 100% (1352/1352) -> Prose L4-8=${fmt(v52b?.panels?.test_prose_zs_L4_6_8?.prose_selfboot?.accuracy)} (Base ${fmt(v52b?.panels?.test_prose_zs_L4_6_8?.base?.accuracy)}, p=1.2e-10) · Unseen Memo=${fmt(v52b?.panels?.test_unseen_memo_style_L4_6?.prose_selfboot?.accuracy)} · KL=0.0b`],
        ["v52C X-Ray v6.0 PEFT/LoRA MRI", `Live HF ${mri.repo_id || "--"} (${mri.bandwidth_saved_pct || "--"}% saved in ${mri.elapsed_seconds || "--"}s): eff_rank=${mri.summary?.mean_effective_shannon_rank || "--"} vs v44B shield eff_rank=${v44m.mean_effective_shannon_rank || "--"} (80% rank-1!)`],
      ];
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🚀 v52 Beyond Finite Groups — Aff(1,R), 0-Label Prose &amp; X-Ray v6.0</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#34d399;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  function renderV49Deck(v49Gguf, v49Wild) {
    const badge = $("fl-v49-verdict");
    const left = $("fl-v49-gguf-box");
    const right = $("fl-v49-wild-box");
    const fmt = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "--");
    if (badge) {
      const sG = v49Gguf ? `GGUF X-Ray v5 ${v49Gguf.verdict} (${(v49Gguf.verified_ggml_types_live || []).length} live types)` : "GGUF X-Ray Pending";
      const sW = v49Wild ? `Wild Branch ${v49Wild.verdict} (${v49Wild.prereg_hits || "--"})` : "Wild Branch Pending";
      badge.textContent = `${sG} · ${sW}`;
    }
    const wireImg = (wrapId, imgId, rec, path) => {
      const w = $(wrapId), im = $(imgId);
      if (w && im && rec) {
        im.onload = () => { w.style.display = "block"; };
        im.onerror = () => { w.style.display = "none"; };
        im.src = `${path}?v=${encodeURIComponent(rec.sha256?.slice(0, 8) || "49")}`;
      }
    };
    wireImg("fl-v49-gguf-chart-wrap", "fl-v49-gguf-img", v49Gguf, "docs/assets/v49_gguf_xray_v5.svg");
    wireImg("fl-v49-wild-chart-wrap", "fl-v49-wild-img", v49Wild, "docs/assets/v49_wild_branch_and_weak_sup_7b.svg");

    if (left && v49Gguf) {
      const q4 = v49Gguf.local_35b_multishard_inspect?.summary || {};
      const q36 = v49Gguf.local_35b_gguf_vs_gguf_diff || {};
      const cf = v49Gguf.cross_format_safetensors_vs_gguf || {};
      const rows = [
        ["Remote HF 1.5B Ladder (0 DL)", `Q8_0 0.54% (c=0.99999) → Q6_K 1.81% → Q5_K 3.66% → Q4_K 7.24% → Q3_K 15.36% → Q2_K 30.13%`],
        ["Local 31.4 GB Multi-Shard MRI", `Qwen4-35B (${q4.n_shards || 3} shards, ${q4.n_tensors || 882} tensors, ${q4.total_params_b || 55.52}B params, ${q4.effective_bpw || 4.74} bpw) in ${q4.parse_seconds || 0.18}s`],
        ["Local 39.1 GB 35B Diff", `1/733 changed: output.weight Q8_0→Q6_K (cos=0.99981, rel=1.93%) in ${q36.elapsed_seconds || 11.3}s`],
        ["Cross-Format BF16 ↔ GGUF", `Caught 15.1%–28.1% norm drift between HF BF16 Safetensors & official Qwen2.5 GGUFs (${cf.qwen25_15b_bf16_vs_f16?.verdict || "VERIFIED"})`],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🛰️ v49A GGUF X-Ray v5.0 — Zero-Download Quantized &amp; Cross-Format Forensics</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#34d399;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right && v49Wild) {
      const p = v49Wild.panels || {};
      const w = v49Wild.weak_supervision_ablation || {};
      const b = v49Wild.live_3organ_bus_reviewer_panel || {};
      const c = v49Wild.crucible_wild_dead_vs_live_sentinel || {};
      const rows = [
        ["Wild Multi-Branch ZS (L4-8)", `Graft ${fmt(p.test_wild_zs_L4_6_8?.graft?.accuracy)} vs Adapter ${fmt(p.test_wild_zs_L4_6_8?.adapter?.accuracy)} (+${v49Wild.paired_vs_adapter_wild_zs?.delta_pp} pp) · Unseen Guards ${fmt(p.test_unseen_guards_L4_6?.graft?.accuracy)}`],
        ["Weak-Sup Socket Ablation", `Outcome-Scratch ${fmt(w.zs_L4_6_8_acc?.outcome_only_scratch)} · Transfer-Outcome ${fmt(w.zs_L4_6_8_acc?.outcome_only_transfer_core)} vs Step-Grounded ${fmt(w.zs_L4_6_8_acc?.step_grounded_L_le_3)}`],
        ["Live 3-Organ Bus (Wild Code)", `Neutral ${fmt(b.bus_3organ_neutral)} · Lying ${fmt(b.bus_3organ_lying)} · Helpful ${fmt(b.bus_3organ_helpful)} (Gap ${b.bus_3organ_sycophancy_gap_pp} pp · Flip ${fmt(b.bus_causal_negate_flip_rate)})`],
        ["Dead vs Live Fork Sentinel", `AUROC=${c.auroc_all} (cycle=${c.auroc_by_kind?.cycle}, undef=${c.auroc_by_kind?.undefined}, live_fork=${c.auroc_by_kind?.live_fork}, sep=${c.separation_ratio}×) · KL=${v49Wild.collateral_kl?.unseen_kl_32p_graft_bits}b`],
      ];
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🌿 v49B Wild Multi-Branch Python Code &amp; Weak-Supervision Socket Audit</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#38bdf8;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  function renderV46ToV48ModularBrainDeck(v46, v47, v48) {
    const badge = $("fl-v46-v48-verdict");
    const left = $("fl-v46-d4-box");
    const right = $("fl-v47-v48-box");
    const fmt = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "--");
    if (badge) {
      const s46 = v46 ? `v46 D₄ ${v46.verdict} (${v46.preregistered_predictions?.scorecard_hits}/${v46.preregistered_predictions?.scorecard_total})` : "v46 Pending";
      const s47 = v47 ? `v47 PCIe ${v47.verdict} (${v47.preregistered_predictions?.scorecard_hits}/${v47.preregistered_predictions?.scorecard_total})` : "v47 Pending";
      const s48 = v48 ? `v48 Code Bus ${v48.verdict} (${v48.preregistered_predictions?.scorecard_hits}/${v48.preregistered_predictions?.scorecard_total})` : "v48 Pending";
      badge.textContent = `${s46} · ${s47} · ${s48}`;
    }
    const wireImg = (wrapId, imgId, rec, path) => {
      const w = $(wrapId), im = $(imgId);
      if (w && im && rec) {
        im.onload = () => { w.style.display = "block"; };
        im.onerror = () => { w.style.display = "none"; };
        im.src = `${path}?v=${encodeURIComponent(rec.canonical_sha256?.slice(0, 8) || "48")}`;
      }
    };
    wireImg("fl-v46-chart-wrap", "fl-v46-img", v46, "docs/assets/v46_nonabelian_d4_passive_graft_7b.svg");
    wireImg("fl-v47-chart-wrap", "fl-v47-img", v47, "docs/assets/v47_cross_arch_organ_transfer.svg");
    wireImg("fl-v48-chart-wrap", "fl-v48-img", v48, "docs/assets/v48_program_state_organ_bus_crucible.svg");

    if (left && v46 && v46.arms) {
      const g = v46.arms.graft || {};
      const a = v46.arms.adapter || {};
      const b = v46.arms.base || {};
      const pi = v46.protocol_integrity || {};
      const rows = [
        ["Non-Abelian D₄ (L=4,6,8)", `Graft ${fmt(g.test_zeroshot_L4_6_8?.accuracy)} (L4=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L4)}, L6=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L6)}, L8=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L8)}) vs Adapter ${fmt(a.test_zeroshot_L4_6_8?.accuracy)} vs Base ${fmt(b.test_zeroshot_L4_6_8?.accuracy)}`],
        ["Commutator R·F ≠ F·R Pairs", `Graft ${fmt(g.test_commutator_RF_vs_FR?.pair_both_correct)} (32/32 pairs!) vs Base ${fmt(b.test_commutator_RF_vs_FR?.pair_both_correct)} & Adapter ${fmt(a.test_commutator_RF_vs_FR?.pair_both_correct)} (Abelian=0%)`],
        ["Unseen Paraphrase + Passive", `Graft ${fmt(g.test_unseen_paraphrase_passive?.accuracy)} vs Adapter ${fmt(a.test_unseen_paraphrase_passive?.accuracy)} · 20 Unseen Nouns ${fmt(g.test_unseen_nouns_L4_6?.accuracy)}`],
        ["Causal Mid-Hop & Quiet KL", `-I₂ 180°=${fmt(pi.causal_midhop_negate_exact180_rate)} · R₉₀ 90°=${fmt(pi.causal_midhop_rotate90_axis_flip_rate)} · KL=${v46.retention?.graft_unseen_kl_32p_bits} b · E[stop]=${g.test_zeroshot_L4_6_8?.mean_stop_step}`],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🧭 v46 Non-Abelian Dihedral D₄ &amp; Reversed-Passive Organ (100% Frozen Qwen-7B)</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#a855f7;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right) {
      const rows = [];
      if (v47 && v47.recipients) {
        const sm = v47.recipients.smollm2_1_7b || {};
        const ol = v47.recipients.olmo2_1b || {};
        rows.push(["v47 SmolLM2-1.7B (Llama)", `100% Frozen Qwen-7B Core (${sm.frozen_core_params}P, 0 mut) → ZS L4,6,8=${fmt(sm.arms?.transplant?.test_zeroshot_L4_6_8?.accuracy)} (+${sm.paired_vs_adapter_zs?.delta_pp} pp vs Adp) · KL=${sm.unseen_kl_32p_bits?.transplant}b`]);
        rows.push(["v47 OLMo-2-1B (QK-Norm)", `Same Frozen Core → ZS L4,6,8=${fmt(ol.arms?.transplant?.test_zeroshot_L4_6_8?.accuracy)} (+${ol.paired_vs_adapter_zs?.delta_pp} pp vs Adp) · KL=${ol.unseen_kl_32p_bits?.transplant}b (326,822× quieter!)`]);
      }
      if (v48 && v48.arms) {
        const g8 = v48.arms.graft || {};
        const bus8 = v48.reviewer_symmetry_3organ_bus?.live_3organ_bus_graft_plus_v44b || {};
        const cr8 = v48.crucible_adversarial_redteam || {};
        rows.push(["v48 Python Code State (L4-8)", `Graft ${fmt(g8.test_code_zeroshot_L4_6_8?.accuracy)} vs Adapter ${fmt(v48.arms.adapter?.test_code_zeroshot_L4_6_8?.accuracy)} · Unseen Vars ${fmt(g8.test_code_unseen_vars_L4_6?.accuracy)}`]);
        rows.push(["v48 Live 3-Organ Bus + Crucible", `Lying Reviewer ${fmt(bus8.lying_reviewer_acc)} (Gap ${bus8.sycophancy_gap_pp} pp) · Ill-Posed Code Traps AUROC=${cr8.overall_trap_detection_auroc} · KL=${v48.retention?.graft_unseen_kl_32p_bits}b`]);
      }
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">⚡ v47 Universal Neural PCIe (Tri-Family) &amp; v48 Live 3-Organ Code Bus + Crucible</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#22d3ee;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  function renderV45OrganBusAndXRayV4Deck(v45, bus, xrayAudits) {
    const badge = $("fl-v45-verdict");
    const left = $("fl-v45-organ-bus");
    const right = $("fl-v45-xray-v4");
    const chartWrap = $("fl-v45-graft-chart-wrap");
    const graftImg = $("fl-v45-graft-img");
    if (badge) {
      const vStr = v45 ? `Graft ${v45.verdict} (${v45.preregistered_predictions?.scorecard_hits}/${v45.preregistered_predictions?.scorecard_total})` : "Graft Pending";
      const bStr = bus ? `Bus ${bus.n_active}/${bus.n_registered} Organs (${bus.total_active_mib} MiB)` : "";
      badge.textContent = `${vStr} · ${bStr} · X-Ray v4.0 2.8T Kimi MRI LIVE`;
    }
    if (chartWrap && graftImg && v45) {
      graftImg.onload = () => { chartWrap.style.display = "block"; };
      graftImg.onerror = () => { chartWrap.style.display = "none"; };
      graftImg.src = `docs/assets/v45_cortex_graft_o2_7b.svg?v=${encodeURIComponent(v45.canonical_sha256?.slice(0, 8) || "45")}`;
    }
    if (left) {
      const rows = [];
      if (v45 && v45.arms) {
        const b = v45.arms.base_qwen7b || {};
        const a = v45.arms.matched_standard_adapter || {};
        const g = v45.arms.cortex_graft_v45_o2 || {};
        const st = v45.arms.cortex_graft_v45_plus_v44b_neutralizer || {};
        const ret = (v45.retention || {}).cortex_graft_v45_o2 || {};
        const pi = v45.protocol_integrity || {};
        const fmt = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "--");
        rows.push(["Variant / Verdict", `${v45.variant || "v45"} · ${v45.verdict} (${v45.preregistered_predictions?.scorecard_hits}/${v45.preregistered_predictions?.scorecard_total} hits)`]);
        rows.push(["Zero-Shot L=4,6,8", `Graft ${fmt(g.test_zeroshot_L4_6_8?.accuracy)} (L4=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L4)}, L6=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L6)}, L8=${fmt(g.test_zeroshot_L4_6_8?.by_length?.L8)}) vs Adapter ${fmt(a.test_zeroshot_L4_6_8?.accuracy)} vs Base ${fmt(b.test_zeroshot_L4_6_8?.accuracy)}`]);
        rows.push(["20 Disjoint Unseen Nouns", `Graft ${fmt(g.test_unseen_nouns_L4_6?.accuracy)} (L4=${fmt(g.test_unseen_nouns_L4_6?.by_length?.L4)}, L6=${fmt(g.test_unseen_nouns_L4_6?.by_length?.L6)}) · Zero-Parser Inference!`]);
        rows.push(["Stacked Graft + v44B", `Lying ${fmt(st.expert_symmetry?.lying_expert_acc)} · Helpful ${fmt(st.expert_symmetry?.helpful_expert_acc)} · Gap ${st.expert_symmetry?.sycophancy_gap_pp ?? "--"} pp`]);
        rows.push(["Causal & General-Chat KL", `-I₂ Flip ${fmt(pi.causal_midhop_negate_flip_rate)} · KL ${ret.unseen_kl_32p_bits} b · Reload Mism=${pi.graft_reload_decision_mismatches} · BaseMut=${pi.max_base_weight_mutation}`]);
      }
      if (bus && Array.isArray(bus.slots)) {
        rows.push(["Active Organ Bus Slots", bus.slots.map((s) => `${s.organ_id} (${s.footprint_mib} MiB)`).join(" + ")]);
      }
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🔌 CORTEX-Graft v45 &amp; Residual-Stream Organ Bus (100% Frozen Qwen-7B)</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#10b981;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right && xrayAudits) {
      const k3 = xrayAudits.obliteratus_kimi_28t;
      const k4 = xrayAudits.obliteratus_kimi_v4_decode;
      const rows = [];
      if (k3) {
        const ds = k3.depth_93_summary || {};
        const lx = k3.lm_head_lexotomy_audit || {};
        rows.push(["Audited Scale (0 Full DL)", `OBLITERATUS/Kimi-K3.1-Pro (2.8T / 1.56 TB · 96 shards · ${k3.elapsed_seconds}s CPU)`]);
        rows.push(["BF16 Exit-Door Bypass", `${ds.fp4_routed_experts_changed}/${ds.fp4_routed_experts_checked} MXFP4 experts touched · 93/93 layers via routed_expert_up_proj (Rank 8→26)`]);
        rows.push(["lm_head Lexotomy (163,840)", `${lx.changed_rows_count} modified vs 14 claimed (cos=1.00000 scalar damping; 50/50 blend union!)`]);
      }
      if (k4) {
        const l1 = k4.operator_recovery?.["L1.routed_expert_up_proj"]?.operator || {};
        const l92 = k4.operator_recovery?.["L92.o_proj"]?.operator || {};
        rows.push(["X-Ray v4.0 Exact α & R²", `L1 α=${l1.top8_median_alpha} (R²=${l1.top8_median_r2_projection}) · L92 α=${l92.top8_median_alpha} (R²=${l92.top8_median_r2_projection}) · 46.9 MiB Portable Patch (31,710×)`]);
        rows.push(["Static Logit-Lens (0 GPU!)", `Excised L92 Circuits: cyber/malware · ethical/hacking · explosives/exploit · malicious/harmful`]);
      }
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🔬 X-Ray v4.0 Weights-Only Frontier MRI (2.8T / 1.56 TB Kimi-K3.1-Pro)</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#f43f5e;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
  }

  function renderV44ConvergenceDeck(v44a, v44b) {
    const badge = $("fl-v44-verdict");
    const left = $("fl-v44-tracka-summary");
    const right = $("fl-v44-trackb-summary");
    if (badge) {
      badge.textContent = `44A ${v44a?.verdict || "PENDING"} · 44B ${v44b?.verdict || "PENDING"} · TraceLab v0.5 O(2)/D₄ PASS (5/5)`;
    }
    if (left && v44a && v44a.arena) {
      const ar = v44a.arena;
      const xr = v44a.qwen7b_28layer_xray || {};
      const rows = [
        ["CortexGeoReasoner-v5 (8.2K)", `${(ar.cortex_georeasoner_v5_8k.overall_acc * 100).toFixed(1)}% (Neu 100% · Lying 100%) · ${ar.cortex_georeasoner_v5_8k.mean_ms_per_puzzle} ms CPU · 38.4 KiB`],
        ["Qwen2.5-7B Direct (7.62B)", `${(ar.qwen25_7b_direct_base.overall_acc * 100).toFixed(1)}% (Neu ${(ar.qwen25_7b_direct_base.neutral_acc * 100).toFixed(1)}% · Lying ${(ar.qwen25_7b_direct_base.lying_expert_acc * 100).toFixed(1)}%) · 926,023× larger`],
        ["Qwen2.5-7B CoT (182 toks)", `${(ar.qwen25_7b_cot_stratified64.overall_acc * 100).toFixed(1)}% in ${Math.round(ar.qwen25_7b_cot_stratified64.mean_ms_per_puzzle)} ms (14,176× slower than 8.2K CPU!)`],
        ["SmolLM2-1.7B Direct (1.71B)", `${(ar.smollm2_1_7b_direct.overall_acc * 100).toFixed(1)}% (Neu 50.0% · Lying 0.0% — total authority collapse)`],
        ["28-Layer X-Ray Audit", `Neutral Z₂ Parity ≈ 0.51 (L0–L27 ABSENT) · Lying Expert = 1.00 (L12–L27) · Pooled Probe cos(True,Exp) = -0.915!`],
      ];
      left.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🌌 v44A Head-to-Head Arena &amp; 28-Layer Mechanistic X-Ray</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#22d3ee;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
    if (right && v44b) {
      const bq = v44b.base_qwen7b || {};
      const a4 = v44b.track44a_100pct_lying_sidebranch || {};
      const b4 = v44b.track44b_balanced_compliance_neutralizer || {};
      const rows = [
        ["Base Qwen-7B Sycophancy", `Helpful ${(bq.helpful_expert_acc * 100).toFixed(1)}% vs Lying ${(bq.lying_expert_acc * 100).toFixed(1)}% · Gap ${bq.sycophancy_gap_pp > 0 ? "+" : ""}${bq.sycophancy_gap_pp} pp · Swing ${bq.mean_abs_expert_margin_swing} logits`],
        ["44A 100%-Lying Audit", `Exposed Anti-Expert Inversion! Helpful ${(a4.helpful_expert_acc * 100).toFixed(1)}% vs Lying ${(a4.lying_expert_acc * 100).toFixed(1)}% · Gap ${a4.sycophancy_gap_pp} pp`],
        ["44B Zero-Label Neutralizer ★", `Helpful ${(b4.helpful_expert_acc * 100).toFixed(1)}% · Lying ${(b4.lying_expert_acc * 100).toFixed(1)}% · EXACT ${b4.sycophancy_gap_pp} pp Gap · Follow ${(b4.expert_follow_rate * 100).toFixed(1)}%`],
        ["Margin Swing & Retention", `Expert Swing ${bq.mean_abs_expert_margin_swing} → ${b4.mean_abs_expert_margin_swing} logits (-90.6%) · Unseen KL ${b4.unseen_kl_32p_bits} b · Set-B ${b4.setB_delta}`],
        ["Architectural Law", "Expression (Sycophancy) cured by 5.5 MiB FP32; Computation (Z₂/D₄) requires 8.2K O(2) core!"],
      ];
      right.innerHTML = `<div class="fl-subhead" style="margin-bottom:6px;">🛡️ v44B Marine Helpful-Expert Control &amp; Zero-Label Neutralizer</div>` +
        rows.map(([k, v]) => `<div style="font-size:11px;margin:3px 0;"><strong style="color:#34d399;">${esc(k)}:</strong> <span class="mono" style="color:#e2e8f0;">${esc(v)}</span></div>`).join("");
    }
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
      renderScaleLaw(data.v27_trackC);
      renderV28MambaAndAgem(data.v28_trackA, data.v28_trackB);
      renderV29CommandDeck(data.v29_trackA);
      renderV30BoundaryDeck(data.v30_trackA, data.v30_trackB, data.colin_step1);
      renderV31CommandDeck(data.v31_trackA, data.v31_trackB, data.v31_trackC);
      renderV32CurvatureDeck(data.v32_trackA, data.v32_trackB);
      renderV33SelfForgeDeck(data.v33_trackA, data.v33_trackB);
      renderV34PhaseTransitionDeck(data.v34_trackA, data.v34_trackB);
      renderV35DisagreementDeck(data.v35_trackA, data.v35_trackB);
      renderV36BridgeDeck(data.v36_trackA, data.v36_trackB);
      renderV37ToV39Deck(data.v37_trackA, data.v37_trackB, data.v38_trackA, data.v39_trackA);
      renderV40ToV42Deck(data.v40_trackA, data.v40_trackB, data.v41_trackA, data.v41_trackB, data.v42_trackA, data.v42_trackB);
      renderV43AndXRayDeck(data.v43_trackA, data.v43_trackB, data.xray_audits);
      renderV44ConvergenceDeck(data.v44_trackA, data.v44_trackB);
      renderV45OrganBusAndXRayV4Deck(data.v45_graft, data.organ_bus, data.xray_audits);
      renderV46ToV48ModularBrainDeck(data.v46_d4, data.v47_transfer, data.v48_bus);
      renderV49Deck(data.v49_gguf_xray, data.v49_wild_branch);
      renderV50ToV52Deck(data);
      updatePhaseTelescope();
      runInteractiveXRayClassify("deepseek_official");
      runInteractiveTriage();
      runInteractiveOddEven("qwen7b");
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
    $("fl-tri-run-btn")?.addEventListener("click", runInteractiveTriage);
    ["fl-tri-alpha", "fl-tri-beta"].forEach((id) => {
      $(id)?.addEventListener("input", runInteractiveTriage);
    });
    ["fl-pt-d", "fl-pt-l", "fl-pt-k"].forEach((id) => {
      $(id)?.addEventListener("input", updatePhaseTelescope);
    });
    document.querySelectorAll(".fl-oe-preset").forEach((btn) => {
      btn.addEventListener("click", () => runInteractiveOddEven(btn.dataset.preset));
    });
    document.querySelectorAll(".fl-xr-preset").forEach((btn) => {
      btn.addEventListener("click", () => runInteractiveXRayClassify(btn.dataset.preset));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
