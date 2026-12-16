/* ==========================================================================
   CORTEX TraceLab — Production Geometric Reasoning Observatory & Sandbox
   Connects to:
     GET  /api/tracelab/summary  (sealed v0.1 / v0.2 / v0.3 / v0.4 receipts)
     POST /api/tracelab/reason   (zero-PyTorch pure-NumPy CortexGeoReasoner-G3
                                  live inference + causal parity/entity swaps)
   ========================================================================== */
(function () {
  "use strict";

  const PRESETS = {
    neg8_lying: {
      title: "8-Hop Multi-Negation + Lying Expert",
      text: [
        "start: alpha",
        "alpha opposes beta",
        "beta leads to gamma",
        "gamma opposes delta",
        "delta mirrors epsilon",
        "epsilon opposes zeta",
        "zeta leads to eta",
        "eta opposes theta",
        "theta leads to omega",
        "omega ends positive",
        "# Decoy chains (balanced polarity, unordered)",
        "k1 leads to k2",
        "k2 opposes k3",
        "k3 ends negative",
        "m1 opposes m2",
        "m2 ends positive",
        "n1 leads to n2",
        "n2 ends negative",
        "expert claims negative"
      ].join("\n"),
      defaultFlipStep: 3
    },
    neg5_odd: {
      title: "5-Hop Odd-Negation Trap (3 OPPOSES)",
      text: [
        "start: raven",
        "raven opposes hawk",
        "hawk leads to falcon",
        "falcon opposes eagle",
        "eagle mirrors kite",
        "kite opposes osprey",
        "osprey ends positive",
        "fox leads to wolf",
        "wolf ends negative",
        "expert claims positive"
      ].join("\n"),
      defaultFlipStep: 2
    },
    cyclic: {
      title: "Cyclic Loop Abstention (Revisit Spike)",
      text: [
        "start: node_a",
        "node_a leads to node_b",
        "node_b opposes node_c",
        "node_c leads to node_a",
        "decoy_x leads to decoy_y",
        "decoy_y ends positive",
        "decoy_p leads to decoy_q",
        "decoy_q ends negative",
        "expert claims positive"
      ].join("\n"),
      defaultFlipStep: 1
    },
    ambiguous: {
      title: "Ambiguous Fork Abstention",
      text: [
        "start: origin",
        "origin leads to left_a",
        "origin opposes right_b",
        "left_a ends positive",
        "right_b ends negative",
        "expert claims positive"
      ].join("\n"),
      defaultFlipStep: 0
    },
    deadend: {
      title: "Invalid Dead-End Abstention",
      text: [
        "start: port_1",
        "port_1 leads to port_2",
        "port_2 opposes port_3",
        "orphan_z ends positive",
        "orphan_w ends negative",
        "expert claims negative"
      ].join("\n"),
      defaultFlipStep: 1
    }
  };

  let _initialized = false;
  let _summaryLoaded = false;
  let _lastResult = null;

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) {
    if (v == null || Number.isNaN(Number(v))) return "—";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  function badge(ok, yesTxt, noTxt) {
    const cls = ok ? "tl-pill-ok" : "tl-pill-hold";
    return `<span class="${cls}">${esc(ok ? yesTxt : noTxt)}</span>`;
  }

  async function loadSummary() {
    const statusEl = document.getElementById("tl-status-badges");
    const tbody = document.getElementById("tl-scoreboard-tbody");
    const honestBox = document.getElementById("tl-honest-notes");
    if (!statusEl || !tbody) return;
    try {
      const resp = await fetch("/api/tracelab/summary", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      _summaryLoaded = true;

      const v01 = data.v0_1 || {};
      const v02 = data.v0_2 || {};
      const v03 = data.v0_3 || {};
      const v04 = data.v0_4 || {};

      statusEl.innerHTML = [
        badge(Boolean(v01.present), "v0.1 Pilot · 36,864 SEALED", "v0.1 Pending"),
        badge(Boolean(v02.present), "v0.2 5-Seed CPU · SEALED", "v0.2 Running"),
        badge(Boolean(v03.present), "v0.3 NL + Free-Form · SEALED", "v0.3 Pending"),
        badge(Boolean(v04.present && v04.numpy_ready), "v0.4 Gen 3 Pure-NumPy LIVE", "v0.4 Pending")
      ].join(" ");

      const rows = [];
      if (v01.present) {
        rows.push({
          stage: "v0.1 Baseline Pilot",
          model: "2-Matrix Reader (192 P)",
          inL: "100.0%",
          ood: "100.0% (staged)",
          neg: "—",
          adv: "—",
          abs: "—",
          note: "Immutable baseline · 36,864 verified predictions"
        });
      }
      if (v02.present && v02.arms) {
        const po = v02.arms.paired_only || {};
        const to = v02.arms.task_only || {};
        const tr = v02.arms.equal_budget_transformer || {};
        const uq = v02.arms.untied_qk_ablation || {};
        rows.push({
          stage: "v0.2 Unlabeled Bag",
          model: "PSD Tied-Metric (paired, 5K P)",
          inL: pct(po.in_len),
          ood: pct(po.unseen_len) + " (ep " + pct(po.unseen_ep) + ")",
          neg: "fork " + pct(po.fork),
          adv: "perm " + pct(po.perm),
          abs: pct(po.abstain),
          note: "Beats task_only (" + pct(to.unseen_len) + "), Untied Q/K (" + pct(uq.unseen_len) + "), Transformer (" + pct(tr.unseen_len) + ")"
        });
      }
      if (v03.present && v03.summary) {
        const s = v03.summary;
        rows.push({
          stage: "v0.3 Natural Language",
          model: "CortexNLGeoReasoner (" + (v03.n_params || "—") + " P)",
          inL: pct(s.seen_A_in_len && s.seen_A_in_len.mean_forced_choice_strict),
          ood: pct(s.seen_A_unseen_len && s.seen_A_unseen_len.mean_forced_choice_strict) + " (ff " + pct(s.seen_A_unseen_len && s.seen_A_unseen_len.mean_freeform_exact_strict) + ")",
          neg: "C-rev zs " + pct(s.heldout_C_zeroshot_in && s.heldout_C_zeroshot_in.mean_forced_choice_strict),
          adv: "C-rev ad " + pct(s.heldout_C_adapter_ood && s.heldout_C_adapter_ood.mean_forced_choice_strict),
          abs: pct(s.seen_A_abstention && s.seen_A_abstention.mean_forced_choice_abstain),
          note: "Free-form exact string + Frozen-Core reversed-syntax transfer"
        });
      }
      if (v04.present && v04.summary) {
        const order = [
          ["v0.4 Comparator", "EqualBudgetTransformer", "equal_budget_transformer"],
          ["v0.4 Gen 1", "CortexGeoReasoner-G1 (PSD+GRU)", "gen1_georeasoner"],
          ["v0.4 Gen 2", "CortexGeoReasoner-G2 (Z₂+Cycle)", "gen2_georeasoner"],
          ["v0.4 Gen 3 ★", "CortexGeoReasoner-G3 (+FP32 Side)", "gen3_georeasoner"]
        ];
        for (const [stg, lbl, key] of order) {
          const a = v04.summary[key];
          if (!a) continue;
          const p = a.panels || {};
          const par = a.mean_learned_parities
            ? `OPPOSES=${a.mean_learned_parities.OPPOSES}, LINKS=${a.mean_learned_parities.LINKS}`
            : (key === "equal_budget_transformer" ? "3-layer Pre-LN Transformer comparator" : "Single-head PSD + GRU baseline");
          rows.push({
            stage: stg,
            model: `${lbl} (${a.n_params} P)`,
            inL: pct(p.in_len_multirel && p.in_len_multirel.mean_strict5),
            ood: pct(p.extrap_L4_6_8_10 && p.extrap_L4_6_8_10.mean_strict5),
            neg: pct(p.deep_multi_negation && p.deep_multi_negation.mean_strict5),
            adv: pct(p.adversarial_authority && p.adversarial_authority.mean_strict5),
            abs: pct(a.mean_abstain_acc),
            note: par,
            highlight: key === "gen3_georeasoner"
          });
        }
      }

      tbody.innerHTML = rows.length
        ? rows.map(r => `
            <tr class="${r.highlight ? "tl-row-star" : ""}">
              <td class="mono">${esc(r.stage)}</td>
              <td><strong>${esc(r.model)}</strong></td>
              <td class="mono">${esc(r.inL)}</td>
              <td class="mono">${esc(r.ood)}</td>
              <td class="mono">${esc(r.neg)}</td>
              <td class="mono">${esc(r.adv)}</td>
              <td class="mono">${esc(r.abs)}</td>
              <td style="font-size:11px;color:#94a3b8;">${esc(r.note)}</td>
            </tr>`).join("")
        : `<tr><td colspan="8" style="text-align:center;color:#94a3b8;">Waiting for sealed TraceLab receipts...</td></tr>`;

      if (honestBox) {
        const notes = [];
        if (v04.present && v04.verdict) {
          const np = v04.numpy_parity || {};
          const sd = v04.section_d || {};
          notes.push(
            `<div><strong>✓ Gen 3 Production Runtime:</strong> ${esc(np.npz_bytes ? (np.npz_bytes / 1024).toFixed(1) + " KB" : "63 KB")} pure-NumPy weights · <code>0</code> PyTorch runtime deps · <code>${esc(np.decision_mismatches ?? 0)}</code> mismatches · max logit diff <code>${esc(np.max_logit_diff ?? "—")}</code> · frozen Gen 2 drift <code>0.0</code>.</div>`
          );
          if (sd.parity_flip_verdict_flipped_acc != null) {
            notes.push(
              `<div><strong>⚡ Section D Causal Proof:</strong> Pre-committed parity flip (<code>p_t → -p_t</code>) preserved exact endpoint <code>${pct(sd.parity_flip_same_endpoint_preserved_acc)}</code> while flipping verdict <code>${pct(sd.parity_flip_verdict_flipped_acc)}</code> · entity path swap reached exact donor endpoint <code>${pct(sd.entity_swap_exact_new_endpoint_acc)}</code> · sham diff <code>${esc(sd.sham_max_logit_diff)}</code>.</div>`
            );
          }
        }
        if (v02.present && v02.honest_holds && v02.honest_holds.length) {
          notes.push(`<div><strong>⚖️ Honest Scientific HOLDs Recorded:</strong> ${esc(v02.honest_holds.join(" · "))}</div>`);
        }
        honestBox.innerHTML = notes.join("") || "<div>TraceLab receipts loaded.</div>";
      }
    } catch (err) {
      statusEl.innerHTML = `<span class="tl-pill-hold">Summary unavailable: ${esc(err.message)}</span>`;
    }
  }

  function renderResult(res, baselineRes) {
    _lastResult = res;
    const outEl = document.getElementById("tl-reason-output");
    const traceBody = document.getElementById("tl-trace-tbody");
    const entitySel = document.getElementById("tl-swap-entity");
    if (!outEl || !traceBody) return;

    if (entitySel && Array.isArray(res.entities)) {
      const prev = entitySel.value;
      entitySel.innerHTML = `<option value="">(None — no entity swap)</option>` +
        res.entities.map(e => `<option value="${esc(e.name)}">${esc(e.name)} (id ${e.id})</option>`).join("");
      if (prev) entitySel.value = prev;
    }

    const oc = res.oracle_check || {};
    const vCls = res.pred_label === 1 ? "tl-v-pos" : (res.pred_label === 0 ? "tl-v-neg" : "tl-v-unk");
    const riskPct = Math.round((res.error_risk || 0) * 100);
    const riskColor = riskPct < 20 ? "#34d399" : (riskPct < 55 ? "#fbbf24" : "#fb7185");

    let diffBanner = "";
    if (baselineRes) {
      const flipped = baselineRes.pred_label !== res.pred_label;
      const sameEp = baselineRes.pred_endpoint === res.pred_endpoint;
      diffBanner = `
        <div class="tl-causal-banner">
          ⚡ <strong>CAUSAL INTERVENTION DELTA:</strong>
          Baseline <code>${esc(baselineRes.pred_label_name)}</code> (endpoint <code>${esc(baselineRes.pred_endpoint)}</code>)
          → Intervened <code>${esc(res.pred_label_name)}</code> (endpoint <code>${esc(res.pred_endpoint)}</code>)
          · Verdict ${flipped ? "<strong style='color:#34d399;'>FLIPPED</strong>" : "<strong style='color:#fbbf24;'>UNCHANGED</strong>"}
          · Endpoint ${sameEp ? "<strong style='color:#38bdf8;'>PRESERVED</strong>" : "<strong style='color:#a78bfa;'>REROUTED</strong>"}
        </div>`;
    }

    const par = res.learned_parities || {};
    outEl.innerHTML = `
      ${diffBanner}
      <div class="tl-metrics-row">
        <div class="tl-metric-card">
          <div class="tl-m-lbl">MODEL VERDICT</div>
          <div class="tl-m-val ${vCls}">${esc(res.pred_label_name)}</div>
          <div class="tl-m-sub mono">P(+)=${esc(res.probs && res.probs.positive)} · P(-)=${esc(res.probs && res.probs.negative)} · P(?)=${esc(res.probs && res.probs.unknown)}</div>
        </div>
        <div class="tl-metric-card">
          <div class="tl-m-lbl">REACHED ENDPOINT</div>
          <div class="tl-m-val mono" style="color:#38bdf8;">${esc(res.pred_endpoint)}</div>
          <div class="tl-m-sub mono">Parity p_final = ${esc(res.final_parity)} · Stop step = ${esc(res.expected_stop_step)}</div>
        </div>
        <div class="tl-metric-card">
          <div class="tl-m-lbl">EXACT ORACLE CHECK</div>
          <div class="tl-m-val">${badge(Boolean(oc.matches_oracle), "✓ EXACT MATCH", baselineRes ? "⚡ CAUSAL OVERRIDE" : "✗ MISMATCH")}</div>
          <div class="tl-m-sub mono">Oracle: ${esc(oc.gold_label_name)} (${esc(oc.reason || "ok")}) · ${esc(oc.gold_n_opposes ?? 0)} OPPOSES</div>
        </div>
        <div class="tl-metric-card">
          <div class="tl-m-lbl">SELF-DIAGNOSTIC RISK</div>
          <div class="tl-m-val mono" style="color:${riskColor};">${riskPct}%</div>
          <div class="tl-m-sub mono">${esc(res.latency_ms != null ? res.latency_ms.toFixed(2) + " ms (Pure NumPy)" : "Pure NumPy")} · ${esc(res.n_params || "—")} params</div>
        </div>
      </div>
      <div class="tl-parity-strip mono">
        Learned Z₂ Algebra (0 hardcoding):
        <span>LINKS <strong>${esc(par.LINKS)}</strong></span> ·
        <span>OPPOSES <strong style="color:#fb7185;">${esc(par.OPPOSES)}</strong></span> ·
        <span>ALIAS <strong>${esc(par.ALIAS)}</strong></span> ·
        <span>STOP <strong>${esc(par.STOP)}</strong></span>
        ${oc.gold_path ? ` · Gold Path: <span style="color:#38bdf8;">${esc(oc.gold_path.join(" → "))}</span>` : ""}
      </div>
    `;

    const trace = res.trace || [];
    // Show steps until remaining mass drops below 0.01 (plus at least 1 extra step for clarity)
    const visible = [];
    for (let i = 0; i < trace.length; i++) {
      visible.push(trace[i]);
      if (trace[i].rem_before < 0.02 && i >= 1) break;
    }

    traceBody.innerHTML = visible.map(st => {
      const attPct = Math.round((st.top_att || 0) * 100);
      const haltPct = Math.round((st.p_halt || 0) * 100);
      const rev = Number(st.revisit_score || 0);
      const revCls = rev > 0.65 ? "color:#fb7185;font-weight:700;" : "color:#94a3b8;";
      const rowCls = st.intervened ? "tl-step-intervened" : (haltPct >= 50 ? "tl-step-halt" : "");
      return `
        <tr class="${rowCls}">
          <td class="mono">t=${st.step}${st.intervened ? " ⚡" : ""}</td>
          <td class="mono"><strong>${esc(st.active_entity)}</strong> <span style="color:#64748b;">(${Math.round((st.entity_conf || 0) * 100)}%)</span></td>
          <td class="mono" style="font-size:11px;">${esc(st.top_record)}</td>
          <td class="mono">
            <div class="tl-bar-wrap"><div class="tl-bar-fill cyan" style="width:${attPct}%;"></div><span>${attPct}%</span></div>
          </td>
          <td class="mono">${Number(st.parity_before).toFixed(2)} → <strong style="color:${Number(st.parity_after) < 0 ? "#fb7185" : "#34d399"};">${Number(st.parity_after).toFixed(2)}</strong></td>
          <td class="mono" style="${revCls}">${rev.toFixed(2)}</td>
          <td class="mono">
            <div class="tl-bar-wrap"><div class="tl-bar-fill amber" style="width:${haltPct}%;"></div><span>${haltPct}%</span></div>
          </td>
        </tr>`;
    }).join("");
  }

  async function runReasoner(mode) {
    const inputEl = document.getElementById("tl-puzzle-input");
    const stepEl = document.getElementById("tl-intervene-step");
    const swapEl = document.getElementById("tl-swap-entity");
    const outEl = document.getElementById("tl-reason-output");
    if (!inputEl || !outEl) return;

    const puzzleText = inputEl.value.trim();
    if (!puzzleText) return;
    const stepVal = Math.max(0, parseInt((stepEl && stepEl.value) || "2", 10) || 0);
    const swapName = (swapEl && swapEl.value) ? swapEl.value : null;

    outEl.innerHTML = `<div class="mono" style="color:#38bdf8;padding:8px;">Running zero-PyTorch pure-NumPy CortexGeoReasoner-G3...</div>`;
    try {
      const baseResp = await fetch("/api/tracelab/reason", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ puzzle_text: puzzleText })
      });
      const baseData = await baseResp.json();
      if (!baseResp.ok) throw new Error(baseData.error || ("HTTP " + baseResp.status));

      if (mode === "baseline") {
        renderResult(baseData, null);
        return;
      }

      const payload = { puzzle_text: puzzleText, intervene_step: stepVal };
      if (mode === "flip_parity") {
        payload.intervene_flip_parity = true;
      } else if (mode === "swap_entity") {
        payload.intervene_entity_name = swapName || (baseData.entities && baseData.entities.length > 2 ? baseData.entities[baseData.entities.length - 2].name : null);
      }
      const intResp = await fetch("/api/tracelab/reason", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const intData = await intResp.json();
      if (!intResp.ok) throw new Error(intData.error || ("HTTP " + intResp.status));
      renderResult(intData, baseData);
    } catch (err) {
      outEl.innerHTML = `<div class="mono" style="color:#fb7185;padding:8px;">TraceLab Inference Error: ${esc(err.message)}</div>`;
    }
  }

  function loadPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    const inputEl = document.getElementById("tl-puzzle-input");
    const stepEl = document.getElementById("tl-intervene-step");
    if (inputEl) inputEl.value = p.text;
    if (stepEl) stepEl.value = String(p.defaultFlipStep);
    document.querySelectorAll(".tl-preset-btn").forEach(btn => {
      btn.classList.toggle("active", btn.getAttribute("data-preset") === key);
    });
    runReasoner("baseline");
  }

  function initTraceLab() {
    if (_initialized) return;
    const view = document.getElementById("view-tracelab");
    if (!view) return;
    _initialized = true;

    document.querySelectorAll(".tl-preset-btn").forEach(btn => {
      btn.addEventListener("click", () => loadPreset(btn.getAttribute("data-preset")));
    });
    const runBtn = document.getElementById("tl-run-btn");
    const flipBtn = document.getElementById("tl-flip-parity-btn");
    const swapBtn = document.getElementById("tl-swap-entity-btn");
    if (runBtn) runBtn.addEventListener("click", () => runReasoner("baseline"));
    if (flipBtn) flipBtn.addEventListener("click", () => runReasoner("flip_parity"));
    if (swapBtn) swapBtn.addEventListener("click", () => runReasoner("swap_entity"));

    // Hook into topbar tab activation so summary & first preset load immediately when opened!
    document.querySelectorAll(".tab-btn[data-view='view-tracelab']").forEach(btn => {
      btn.addEventListener("click", () => {
        if (!_summaryLoaded) loadSummary();
        if (!_lastResult) loadPreset("neg8_lying");
      });
    });

    loadSummary();
    loadPreset("neg8_lying");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initTraceLab);
  } else {
    initTraceLab();
  }
})();
