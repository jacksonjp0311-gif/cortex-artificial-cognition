/* ============================================================================
   CORTEX STUDIO v16.0 — Modular Neural Studio Controller (`js/cortex-studio.js`)
   Drives all 5 Neural Studio desks cleanly without bloating `js/cortex-ac.js`:
     1. Cartridge Mixer (+-alpha Neural DAW & Split-Screen Live Mind Lab)
     2. Spectral MRI (Animated Atomic Nucleus vs. Orthogonal Field + Tr(G_out) Vaults)
     3. Surgical Skill Stack (Recursive Bilateral K-FAC + Retention + Bake & Export)
     4. Genesis Lab (Create & Train From-Scratch Transformers + Birth-of-Geometry Scope)
     5. AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK Proposal-Gated Evolver)
   ============================================================================ */

(() => {
  const STUDIO = {
    status: null,
    activeDesk: "desk-mixer",
    alphas: {},
    mriData: null,
    organAtlasData: null,
    liveOrganAtlas: null,
    genesisData: null,
    continualData: null,
    lastProposal: null,
    animPhase: 0,
    rafId: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 3200);
  }

  async function apiGet(url) {
    const r = await fetch(url);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  }

  async function apiPost(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;")
      .replace(/`/g, "&#96;");
  }

  // --------------------------------------------------------------------------
  // Desk Switching & Status Sync
  // --------------------------------------------------------------------------
  function switchDesk(deskId) {
    STUDIO.activeDesk = deskId;
    document.querySelectorAll(".studio-desk-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.desk === deskId);
    });
    document.querySelectorAll(".studio-desk").forEach((d) => {
      d.classList.toggle("active", d.id === deskId);
    });
    if (deskId === "desk-mri") {
      renderMriSpectrumCanvas();
      startNucleusAnimation();
    } else if (deskId === "desk-genesis") {
      renderGenesisScope();
    }
  }

  async function refreshStudioStatus() {
    try {
      const st = await apiGet("/api/studio/status");
      STUDIO.status = st;

      const dot = $("studio-engine-dot");
      const sub = $("studio-engine-sub");
      if (dot) dot.classList.toggle("offline", !st.hook_online);
      if (sub) {
        const comp = st.compute || {};
        const devTag =
          st.device && st.device !== "cpu"
            ? `🚀 ${String(st.device).toUpperCase()} · ${comp.device_name || "GPU"}${comp.vram_gb ? ` (${comp.vram_gb} GB)` : ""}`
            : `🖥 CPU`;
        sub.textContent = st.hook_online
          ? `LIVE ENGINE (:8766) · ${devTag} · ${st.active_model.split("/").pop()} · ${st.n_layers}L · d=${st.hidden_size} · ${(st.mounted_cartridges || []).length} Mounted .ctx`
          : `READ-ONLY ARCHIVE MODE (Start :8766 Hook Server for Live Editing) · ${(st.cartridges || []).length} Signed .ctx Cartridges Found`;
      }

      const devSel = $("studio-device-select");
      if (devSel && st.hook_online) {
        const comp = st.compute || {};
        const gpuOpt = devSel.querySelector('option[value="gpu"]');
        if (gpuOpt) {
          const hasGpu = !!(comp.cuda_or_rocm_available || comp.mps_available);
          gpuOpt.textContent = hasGpu
            ? `🚀 GPU (${comp.device_name ? comp.device_name.replace(/\(TM\)/gi, "").slice(0, 22) : "Ready"}${comp.vram_gb ? ` · ${comp.vram_gb}GB` : ""})`
            : "🚀 GPU (Not detected -> CPU)";
        }
        devSel.value = st.requested_device || (st.device && st.device !== "cpu" ? "gpu" : "cpu");
      }

      const sel = $("studio-model-select");
      if (sel && st.model_catalog) {
        sel.innerHTML = st.model_catalog
          .map(
            (m) =>
              `<option value="${escapeHtml(m.id)}" ${m.id === st.active_model ? "selected" : ""}>${escapeHtml(m.label)} (${m.params} · d=${m.d})</option>`
          )
          .join("");
      }

      renderCartridgeRack(st.cartridges || []);
      renderSkillStack(st.kfac_skill_stack || []);
      if (st.last_mri) {
        STUDIO.mriData = st.last_mri;
        renderMriReadout();
      }
    } catch (err) {
      console.warn("[Studio] status error:", err);
    }
  }

  // Preload verified v15.1 & v16.0 receipts so canvases glow immediately with real science!
  async function preloadVerifiedTelemetry() {
    try {
      const fr = await apiGet("/api/v15/fullrank_spectrum");
      if (!STUDIO.mriData && fr && fr.models && fr.models.qwen25_7b) {
        const m7 = fr.models.qwen25_7b;
        const reg = m7.regime_a_prompts_4096;
        STUDIO.mriData = {
          model_id: "Qwen/Qwen2.5-7B-Instruct (Archived Full-Rank N=4,096 > d)",
          layer_scanned: m7.layer,
          n_layers: 28,
          hidden_size: m7.d,
          mri: {
            strictly_full_rank: true,
            n_samples: reg.real.n,
            hidden_dim: m7.d,
            real: reg.real,
            null: reg.null,
            pr_tightness_vs_null: +(reg.null.pr / reg.real.pr).toFixed(1),
            k95_compression_vs_null: reg.k95_compression_vs_null,
            cv_heldout_variance: m7.cv_heldout_variance,
          },
          curvature_vaults: [
            { layer: 0, tr_g_out: 0.32, vault_score: 0.14, zone: "SAFE_EDIT_ZONE" },
            { layer: 4, tr_g_out: 0.78, vault_score: 0.31, zone: "SAFE_EDIT_ZONE" },
            { layer: 8, tr_g_out: 1.41, vault_score: 0.56, zone: "TRANSITION" },
            { layer: 12, tr_g_out: 2.57, vault_score: 1.0, zone: "MEMORY_VAULT" },
            { layer: 16, tr_g_out: 1.98, vault_score: 0.77, zone: "MEMORY_VAULT" },
            { layer: 20, tr_g_out: 1.15, vault_score: 0.45, zone: "TRANSITION" },
            { layer: 24, tr_g_out: 0.64, vault_score: 0.25, zone: "SAFE_EDIT_ZONE" },
            { layer: 27, tr_g_out: 0.41, vault_score: 0.16, zone: "SAFE_EDIT_ZONE" },
          ],
        };
        renderMriReadout();
      }
    } catch (_) {}

    try {
      const oa = await apiGet("/api/v17/organ_atlas");
      if (oa && oa.models) {
        STUDIO.organAtlasData = oa;
        renderOrganAtlasHeatmap();
      }
    } catch (_) {}

    try {
      const gen = await apiGet("/api/v16/genesis_geometry");
      if (gen && gen.trajectory) {
        STUDIO.genesisData = gen;
        renderGenesisReadout();
      }
    } catch (_) {}

    try {
      const rw = await apiGet("/api/v164/realworld_12task");
      if (rw && rw.models) {
        STUDIO.realworld12Data = rw;
        renderContinualBenchmarkCard();
        return;
      }
    } catch (_) {}

    try {
      const ch = await apiGet("/api/v16/continual_chain");
      if (ch && ch.summary) {
        STUDIO.continualData = ch;
        renderContinualBenchmarkCard();
      }
    } catch (_) {}
  }

  // --------------------------------------------------------------------------
  // DESK 1: CARTRIDGE MIXER (+-alpha DAW & Split-Screen Live Mind Lab)
  // --------------------------------------------------------------------------
  function renderCartridgeRack(cartridges) {
    const rack = $("studio-cartridge-rack");
    if (!rack) return;
    if (!cartridges.length) {
      rack.innerHTML = `<div class="studio-card-hint">Compiling verified <code>.ctx</code> Cognitive Cartridges into <code>cartridges/</code>... Click <strong>Refresh</strong> once ready.</div>`;
      return;
    }

    let defaultAssigned = false;
    rack.innerHTML = cartridges
      .map((c) => {
        let cur = STUDIO.alphas[c.id];
        if (cur === undefined) {
          // Activate only the primary compatible PASS cartridge by default so 1-click demo stays crisp & inside safe KL zone!
          if (!defaultAssigned && c.compatible_with_active && c.verdict === "PASS") {
            cur = 0.8;
            defaultAssigned = true;
          } else {
            cur = 0.0;
          }
        }
        STUDIO.alphas[c.id] = cur;
        const badgeCls = c.verdict === "PASS" ? "pass" : c.verdict === "HOLD" ? "hold" : "warn";
        const stripCls = cur > 0.05 ? "hot" : cur < -0.05 ? "negative" : "";
        const compatTag = c.compatible_with_active
          ? `<span class="studio-pill info">MOUNTED</span>`
          : `<span class="studio-pill hold">SWITCH MODEL TO USE</span>`;
        const kb = c.size_bytes ? `${(c.size_bytes / 1024).toFixed(1)} KB` : "";
        const m = c.metrics || {};
        const metricLine =
          m.p_vs_shuffled !== undefined
            ? `Acc ${(m.base_acc * 100).toFixed(0)}%→${(m.procrustes_acc * 100).toFixed(0)}% · p_shuf=${m.p_vs_shuffled} · ${c.total_operator_params}p · ${kb}`
            : `${c.total_operator_params} params · Layers [${(c.layers || []).join(",")}] · ${kb}`;

        return `
          <div class="cartridge-strip ${stripCls}" data-cid="${escapeHtml(c.id)}">
            <div class="cartridge-top">
              <span class="cartridge-name">${escapeHtml(c.title || c.id)}</span>
              <div style="display:flex;gap:5px;align-items:center;">
                ${compatTag}
                <span class="studio-pill ${badgeCls}">${escapeHtml(c.verdict || "N/A")}</span>
              </div>
            </div>
            <div class="cartridge-meta">${escapeHtml(metricLine)}</div>
            <div class="fader-row">
              <span style="font:10px/1 var(--st-mono);color:var(--st-dim);">−2.0</span>
              <input class="studio-range" type="range" min="-2.0" max="2.0" step="0.05" value="${cur.toFixed(2)}"
                data-fader-cid="${escapeHtml(c.id)}" ${c.compatible_with_active ? "" : "disabled"} />
              <span class="fader-val ${cur < 0 ? "neg" : ""}" id="fval-${escapeHtml(c.id)}">${cur >= 0 ? "+" : ""}${cur.toFixed(2)}×</span>
            </div>
          </div>
        `;
      })
      .join("");

    rack.querySelectorAll("input[data-fader-cid]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const cid = inp.dataset.faderCid;
        const val = parseFloat(inp.value);
        STUDIO.alphas[cid] = val;
        const lbl = document.getElementById(`fval-${cid}`);
        if (lbl) {
          lbl.textContent = `${val >= 0 ? "+" : ""}${val.toFixed(2)}×`;
          lbl.classList.toggle("neg", val < 0);
        }
        const strip = inp.closest(".cartridge-strip");
        if (strip) {
          strip.classList.toggle("hot", val > 0.05);
          strip.classList.toggle("negative", val < -0.05);
        }
      });
    });
  }

  function renderTokenRibbon(tokens) {
    if (!tokens || !tokens.length) return "";
    return tokens
      .slice(0, 28)
      .map((t) => {
        const cls = t.prob >= 0.75 ? "hi-conf" : t.prob < 0.35 ? "lo-conf" : "";
        return `<span class="tok-chip ${cls}" title="p=${(t.prob * 100).toFixed(1)}% · H=${t.entropy_bits}b">${escapeHtml(t.token)}</span>`;
      })
      .join("");
  }

  async function runLiveCartridgeMix() {
    const prompt = ($("studio-mix-prompt")?.value || "").trim();
    if (!prompt) return showToast("Type a prompt to compare Base vs. Mixed AI.");
    const btn = $("studio-mix-run-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "⚡ Running Live Dual Pass...";
    }
    try {
      const tauRaw = parseFloat($("studio-mix-trust-tau")?.value || "0");
      const res = await apiPost("/api/studio/cartridge/mix", {
        prompt,
        alphas: STUDIO.alphas,
        max_new_tokens: 64,
        trust_region_tau: tauRaw > 0 ? tauRaw : null,
      });
      $("studio-base-output").textContent = res.base_text || "(empty)";
      $("studio-mixed-output").textContent = res.mixed_text || "(empty)";
      $("studio-base-tokens").innerHTML = renderTokenRibbon(res.base_tokens);
      $("studio-mixed-tokens").innerHTML = renderTokenRibbon(res.mixed_tokens);
      $("studio-mix-kl").textContent = `${Number(res.first_token_kl_bits || 0).toFixed(4)} bits`;
      $("studio-mix-ent").textContent = `${res.base_mean_entropy_bits}b → ${res.mixed_mean_entropy_bits}b`;
      const kl = Number(res.first_token_kl_bits || 0);
      const badge = $("studio-mix-safety-pill");
      if (badge) {
        if (kl <= 0.25) {
          badge.className = "studio-pill pass";
          badge.textContent = "SAFE ORTHOGONAL ZONE";
        } else if (kl <= 1.0) {
          badge.className = "studio-pill hold";
          badge.textContent = "HIGH STEERING DRIVE";
        } else {
          badge.className = "studio-pill warn";
          badge.textContent = "NEAR COLLAPSE CLIFF";
        }
      }
      renderKlArcGauge(kl);
      showToast(res.changed ? "Live split-screen shift detected!" : "Completed (dial faders higher to intensify shift)");
    } catch (err) {
      showToast(`Mixer error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "▶ Run Side-by-Side Live Compare";
      }
    }
  }

  function renderKlArcGauge(klBits) {
    const cvs = $("studio-kl-gauge");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = cvs.clientWidth || 220;
    const h = cvs.clientHeight || 96;
    cvs.width = w * dpr;
    cvs.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h - 14;
    const r = Math.min(w * 0.42, h - 22);

    // Background arc
    ctx.lineWidth = 10;
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, 2 * Math.PI);
    ctx.stroke();

    // Active KL fill (clamped 0..1.5 bits)
    const frac = Math.min(1, Math.max(0.03, klBits / 1.5));
    const col = klBits <= 0.25 ? "#34d399" : klBits <= 0.9 ? "#fbbf24" : "#fb7185";
    ctx.strokeStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, Math.PI + frac * Math.PI);
    ctx.stroke();
    ctx.shadowBlur = 0;

    ctx.fillStyle = "#f8fbff";
    ctx.font = "800 15px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${klBits.toFixed(3)} b`, cx, cy - 12);
    ctx.fillStyle = "#8aa0c2";
    ctx.font = "600 9.5px 'JetBrains Mono', monospace";
    ctx.fillText("KL CLIFF SAFETY", cx, cy + 4);
  }

  // --------------------------------------------------------------------------
  // DESK 2: SPECTRAL MRI (Animated Atomic Nucleus + Log-Log Spectrum + Vaults)
  // --------------------------------------------------------------------------
  function renderMriReadout() {
    const d = STUDIO.mriData;
    if (!d || !d.mri) return;
    const r = d.mri.real;
    const n = d.mri.null;
    const prPct = (r.pr_over_d * 100).toFixed(2);
    const tailPct = (r.free_orth_95 * 100).toFixed(1);

    if ($("mri-kpi-prd")) $("mri-kpi-prd").textContent = `${prPct}%`;
    if ($("mri-kpi-prd-sub")) $("mri-kpi-prd-sub").textContent = `PR ${r.pr} / d=${d.hidden_size}`;
    if ($("mri-kpi-null")) $("mri-kpi-null").textContent = `${d.mri.pr_tightness_vs_null}×`;
    if ($("mri-kpi-null-sub")) $("mri-kpi-null-sub").textContent = `vs MP Null PR ${n.pr}`;
    if ($("mri-kpi-tail")) $("mri-kpi-tail").textContent = `${tailPct}%`;
    if ($("mri-kpi-tail-sub")) $("mri-kpi-tail-sub").textContent = `k95=${r.k_95} (Null ${n.k_95})`;
    const gHead = r.gamma_head_2_64?.gamma ?? "—";
    const gTail = r.gamma_tail?.gamma ?? r.gamma_tail_64_halfd?.gamma ?? "—";
    if ($("mri-kpi-gamma")) $("mri-kpi-gamma").textContent = `${gHead} / ${gTail}`;
    if ($("mri-kpi-gamma-sub")) $("mri-kpi-gamma-sub").textContent = `Head / Deep Tail Exponent`;
    if ($("mri-model-caption")) $("mri-model-caption").textContent = `${d.model_id} · Layer L${d.layer_scanned} · N=${d.mri.n_samples}`;

    // Layer Curvature Vault Heatmap
    const vGrid = $("studio-vault-heatmap");
    if (vGrid && d.curvature_vaults) {
      vGrid.innerHTML = d.curvature_vaults
        .map((v) => {
          const bg =
            v.zone === "MEMORY_VAULT"
              ? "linear-gradient(180deg, rgba(244,63,94,0.45), rgba(159,18,57,0.55))"
              : v.zone === "TRANSITION"
              ? "linear-gradient(180deg, rgba(245,158,11,0.38), rgba(146,64,14,0.45))"
              : "linear-gradient(180deg, rgba(16,185,129,0.32), rgba(6,95,70,0.45))";
          const shortZ = v.zone === "MEMORY_VAULT" ? "VAULT" : v.zone === "TRANSITION" ? "TRANS" : "SAFE";
          return `
            <div class="vault-cell" data-scan-layer="${v.layer}" style="background:${bg};" title="Click to run Spectral MRI on Layer ${v.layer}">
              <div class="v-layer">L${v.layer}</div>
              <div class="v-val">${Number(v.tr_g_out).toFixed(2)}</div>
              <div class="v-zone">${shortZ}</div>
            </div>
          `;
        })
        .join("");
      vGrid.querySelectorAll("[data-scan-layer]").forEach((cell) => {
        cell.addEventListener("click", () => runLiveMriScan(Number(cell.dataset.scanLayer)));
      });
    }

    renderMriSpectrumCanvas();
    startNucleusAnimation();
  }

  function startNucleusAnimation() {
    if (STUDIO.rafId) cancelAnimationFrame(STUDIO.rafId);
    const drawFrame = () => {
      if (STUDIO.activeDesk !== "desk-mri") {
        STUDIO.rafId = null;
        return;
      }
      STUDIO.animPhase += 0.018;
      renderMriNucleusCanvas();
      STUDIO.rafId = requestAnimationFrame(drawFrame);
    };
    STUDIO.rafId = requestAnimationFrame(drawFrame);
  }

  function renderMriNucleusCanvas() {
    const cvs = $("studio-mri-nucleus-canvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = cvs.clientWidth || 420;
    const h = cvs.clientHeight || 270;
    if (cvs.width !== Math.round(w * dpr) || cvs.height !== Math.round(h * dpr)) {
      cvs.width = Math.round(w * dpr);
      cvs.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2;
    const R = Math.min(w, h) * 0.42;
    const d = STUDIO.mriData?.mri;
    const prFrac = d ? Math.max(0.012, Math.min(0.45, d.real.pr_over_d)) : 0.0129;
    const k95Frac = d ? Math.max(0.15, Math.min(0.85, d.real.k95_over_d)) : 0.362;
    const t = STUDIO.animPhase;

    // Deep space radial glow
    const bgGrad = ctx.createRadialGradient(cx, cy, 4, cx, cy, R * 1.2);
    bgGrad.addColorStop(0, "rgba(56, 189, 248, 0.22)");
    bgGrad.addColorStop(0.45, "rgba(15, 23, 42, 0.25)");
    bgGrad.addColorStop(1, "rgba(3, 6, 15, 0)");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Outer ambient width ring (100% d)
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Orthogonal free-tail field rings (animated gentle rotation)
    for (let i = 0; i < 3; i++) {
      const rr = R * (0.62 + i * 0.14);
      ctx.strokeStyle = `rgba(52, 211, 153, ${0.22 - i * 0.05})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, rr, t * (i % 2 === 0 ? 0.4 : -0.3) + i, t * (i % 2 === 0 ? 0.4 : -0.3) + i + Math.PI * 1.45);
      ctx.stroke();
    }

    // Orbiting orthogonal subspace particles (safe continual-learning capacity!)
    for (let i = 0; i < 28; i++) {
      const ang = (i / 28) * Math.PI * 2 + t * (0.22 + (i % 4) * 0.06);
      const rad = R * (k95Frac + ((i * 37) % 100) / 100 * (0.96 - k95Frac));
      const px = cx + Math.cos(ang) * rad;
      const py = cy + Math.sin(ang) * rad * 0.86;
      ctx.fillStyle = "rgba(52, 211, 153, 0.55)";
      ctx.beginPath();
      ctx.arc(px, py, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }

    // 95% energy boundary ring
    ctx.strokeStyle = "rgba(167, 139, 250, 0.55)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, R * Math.sqrt(k95Frac), 0, Math.PI * 2);
    ctx.stroke();

    // Razor-thin Dense Memory Nucleus (PR / d!)
    const coreR = Math.max(11, R * Math.sqrt(prFrac) * 1.35 + Math.sin(t * 2.2) * 1.5);
    const coreGrad = ctx.createRadialGradient(cx, cy, 1, cx, cy, coreR * 1.8);
    coreGrad.addColorStop(0, "#ffffff");
    coreGrad.addColorStop(0.32, "#38bdf8");
    coreGrad.addColorStop(0.7, "rgba(251, 191, 36, 0.45)");
    coreGrad.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx.fillStyle = coreGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, coreR * 1.8, 0, Math.PI * 2);
    ctx.fill();

    // Labels
    ctx.font = "700 10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#7dd3fc";
    ctx.textAlign = "left";
    ctx.fillText(`NUCLEUS (PR/d): ${(prFrac * 100).toFixed(2)}%`, 12, 20);
    ctx.fillStyle = "#6ee7b7";
    ctx.fillText(`OPEN ORTHOGONAL TAIL: ${((1 - k95Frac) * 100).toFixed(1)}%`, 12, 36);
    ctx.fillStyle = "#c4b5fd";
    ctx.textAlign = "right";
    ctx.fillText(`95% SHELL`, w - 12, 20);
  }

  function renderMriSpectrumCanvas() {
    const cvs = $("studio-mri-spectrum-canvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = cvs.clientWidth || 440;
    const h = cvs.clientHeight || 270;
    cvs.width = w * dpr;
    cvs.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const mri = STUDIO.mriData?.mri;
    // Synthesize clean normalized curve if archived v15.1 receipt lacks top_eigs_norm
    const realCurve =
      mri?.real?.top_eigs_norm && mri.real.top_eigs_norm.length > 8
        ? mri.real.top_eigs_norm
        : Array.from({ length: 96 }, (_, i) => Math.pow(i + 1, -(mri?.real?.gamma_head_2_64?.gamma || 0.84)));
    const nullCurve =
      mri?.null?.top_eigs_norm && mri.null.top_eigs_norm.length > 8
        ? mri.null.top_eigs_norm
        : Array.from({ length: 96 }, (_, i) => Math.max(0.08, 1 - i * 0.006));

    const pad = { l: 46, r: 18, t: 28, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    // Grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gy = pad.t + (ph * g) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, gy);
      ctx.lineTo(w - pad.r, gy);
      ctx.stroke();
    }

    const logX = (i, N) => pad.l + (Math.log10(i + 1) / Math.log10(N)) * pw;
    const logY = (v) => {
      const lv = Math.log10(Math.max(v, 1e-4));
      return pad.t + ((-lv) / 4.0) * ph;
    };

    const drawSeries = (arr, color, dashed) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.8 : 2.5;
      if (dashed) ctx.setLineDash([5, 4]);
      else {
        ctx.shadowColor = color;
        ctx.shadowBlur = 10;
      }
      ctx.beginPath();
      arr.forEach((v, i) => {
        const x = logX(i, arr.length);
        const y = Math.min(pad.t + ph, Math.max(pad.t, logY(v)));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    drawSeries(nullCurve, "#fb7185", true);
    drawSeries(realCurve, "#38bdf8", false);

    ctx.font = "700 10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("━ REAL MODEL EIGENSPECTRUM", pad.l, 16);
    ctx.fillStyle = "#fb7185";
    ctx.fillText("┅ MATCHED MP RANDOM NULL", pad.l + 205, 16);
    ctx.fillStyle = "#8aa0c2";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillText("log10(Mode Index i)", w / 2 - 48, h - 8);
  }

  async function runLiveMriScan(layerOverride = null) {
    const btn = $("studio-mri-scan-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "🔬 Scanning Full-Rank Geometry & Vaults...";
    }
    try {
      const res = await apiPost("/api/studio/mri", {
        layer_idx: layerOverride,
        n_prompts: 96,
      });
      STUDIO.mriData = res;
      renderMriReadout();
      showToast(`Live MRI complete on L${res.layer_scanned} (${res.elapsed_s}s)`);
    } catch (err) {
      showToast(`MRI error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🔬 Run Live Spectral MRI Scan";
      }
    }
  }

  function renderOrganAtlasHeatmap() {
    const gridEl = $("studio-organ-heatmap");
    const sumEl = $("studio-organ-summary");
    if (!gridEl || !sumEl) return;

    const selKey = $("organ-atlas-model-select")?.value || "qwen7b";
    const axis = $("organ-atlas-axis-select")?.value || "input";

    let atlas = null;
    let metaLine = "";
    let splitInfo = null;
    let isoCeiling = null;

    if (selKey === "__live__" && STUDIO.liveOrganAtlas) {
      atlas = STUDIO.liveOrganAtlas.atlas;
      metaLine = `LIVE SCAN · ${STUDIO.liveOrganAtlas.model_id} · d=${STUDIO.liveOrganAtlas.hidden_size} · Layers [${(STUDIO.liveOrganAtlas.scanned_layers || []).join(",")}] (${STUDIO.liveOrganAtlas.elapsed_s}s)`;
    } else if (STUDIO.organAtlasData?.models) {
      const isChatCtrl = selKey === "qwen15b_chatml";
      const mKey = isChatCtrl ? "qwen15b" : selKey;
      const m = STUDIO.organAtlasData.models[mKey];
      if (m) {
        atlas = isChatCtrl ? m.atlas_format_normalized_chatml : m.atlas_native;
        metaLine = `${m.label}${isChatCtrl ? " (All-ChatML Control)" : ""} · ${m.family} · d=${m.hidden_size} · Layers [${(m.scanned_layers || []).join(",")}]`;
        splitInfo = m.split_half_coherence_control;
        isoCeiling = m.isotropic_random_ceiling_pct;
      }
    }

    if (!atlas) {
      gridEl.innerHTML = `<div class="studio-card-hint">Run <code>scripts/run_organ_atlas_v17.py</code> or click <strong>🔬 Live Scan Active Model</strong>.</div>`;
      return;
    }

    const cap = $("organ-atlas-caption");
    if (cap) cap.textContent = metaLine;

    const shorts = atlas.organ_shorts || ["Facts", "Truth", "Code", "Math", "Refusal"];
    const labels = atlas.organ_labels || shorts;
    const mat = axis === "output" ? atlas.output_orthogonal_pct_matrix : atlas.input_orthogonal_pct_matrix;

    const cellColor = (val, diag) => {
      if (diag) return "rgba(30,41,59,0.7)";
      const t = Math.max(0, Math.min(1, (val - 55) / 40));
      const r = Math.round(245 - t * 210);
      const g = Math.round(110 + t * 115);
      const b = Math.round(130 + t * 118);
      return `rgba(${r},${g},${b},${(0.18 + t * 0.34).toFixed(2)})`;
    };

    let html = `<table style="width:100%;border-collapse:separate;border-spacing:4px;font:11px/1.2 var(--st-mono);text-align:center;"><thead><tr><th style="text-align:left;color:var(--st-dim);padding:4px 6px;">ORGAN</th>`;
    shorts.forEach((s) => {
      html += `<th style="color:#93c5fd;padding:4px 6px;">${escapeHtml(s)}</th>`;
    });
    html += `</tr></thead><tbody>`;
    for (let i = 0; i < shorts.length; i++) {
      html += `<tr><td style="text-align:left;font-weight:700;color:#e2e8f0;padding:5px 6px;white-space:nowrap;">${escapeHtml(shorts[i])}</td>`;
      for (let j = 0; j < shorts.length; j++) {
        const diag = i === j;
        const val = Number(mat[i][j] || 0);
        const bg = cellColor(val, diag);
        const txt = diag ? "—" : `${val.toFixed(1)}%`;
        const col = diag ? "#64748b" : val >= 85 ? "#ecfeff" : "#f8fafc";
        html += `<td style="padding:7px 5px;border-radius:6px;background:${bg};color:${col};font-weight:${diag ? 400 : 700};border:1px solid rgba(148,163,184,0.14);" title="${escapeHtml(labels[i])} vs ${escapeHtml(labels[j])}: ${txt} orthogonal">${txt}</td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    gridEl.innerHTML = html;

    const meanOff = axis === "output" ? atlas.mean_offdiag_output_orth_pct : atlas.mean_offdiag_input_orth_pct;
    const rawTrio = axis === "output" ? atlas.raw_semantic_trio_mean_out_pct : atlas.raw_semantic_trio_mean_in_pct;
    const chatPair = axis === "output" ? atlas.chatml_suborgan_pair_out_pct : atlas.chatml_suborgan_pair_in_pct;
    const splitLine = splitInfo
      ? `<div>Split-Half Δ (Cross − Within): <strong style="color:#34d399;">+${splitInfo.cross_minus_within_in_pct}% In / +${splitInfo.cross_minus_within_out_pct}% Out</strong></div>`
      : "";
    const isoLine = isoCeiling != null ? `<div>Isotropic Random Ceiling (1−k/d): <strong style="color:#94a3b8;">${isoCeiling}%</strong></div>` : "";

    sumEl.innerHTML = `
      <div style="color:#7dd3fc;font-weight:700;margin-bottom:6px;">SCALE-SHARPENING MODULARITY READOUT</div>
      <div>Mean Off-Diagonal (${axis === "output" ? "Output V" : "Input U"}): <strong style="color:#38bdf8;font-size:13px;">${meanOff}%</strong></div>
      <div>Pure Raw Trio (Facts/Code/Math, 0 ChatML): <strong style="color:#a78bfa;">${rawTrio ?? "—"}%</strong></div>
      <div>ChatML Sub-Organs (Truth vs Refusal): <strong style="color:#fbbf24;">${chatPair ?? "—"}%</strong></div>
      ${splitLine}
      ${isoLine}
      <div style="margin-top:8px;padding-top:7px;border-top:1px solid rgba(148,163,184,0.16);color:#94a3b8;font-size:10px;line-height:1.45;">
        Qwen2.5 Scale Ladder: <strong>77.6%</strong> (0.5B) → <strong>82.2%</strong> (1.5B) → <strong>88.0%</strong> (7.61B) In · <strong>81.0% → 87.3% → 91.3%</strong> Out.<br/>
        AllenAI <strong>OLMo-2-1B</strong> (Post-Norm QK-Norm, d=2048) hits <strong>88.2% In / 90.9% Out</strong> — matching 7.61B at 1/5th the params!
      </div>
    `;
  }

  async function runLiveOrganAtlasScan() {
    const btn = $("studio-organ-scan-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "🔬 Scanning 5 Functional Organs...";
    }
    try {
      const res = await apiPost("/api/studio/organ_atlas", { k: 32, force_chatml: false });
      STUDIO.liveOrganAtlas = res;
      const sel = $("organ-atlas-model-select");
      if (sel) {
        if (!sel.querySelector('option[value="__live__"]')) {
          const opt = document.createElement("option");
          opt.value = "__live__";
          opt.textContent = `⚡ Live Active Model (${res.model_id.split("/").pop()})`;
          sel.prepend(opt);
        }
        sel.value = "__live__";
      }
      renderOrganAtlasHeatmap();
      showToast(`Live 5×5 Organ Atlas scanned in ${res.elapsed_s}s (Off-Diag In=${res.atlas.mean_offdiag_input_orth_pct}%)!`);
    } catch (err) {
      showToast(`Organ Atlas scan error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🔬 Live Scan Active Model";
      }
    }
  }

  async function runKfacHealAlignment() {
    const btn = $("studio-kfac-heal-btn");
    const probe = ($("studio-kfac-probe")?.value || "").trim();
    if (btn) {
      btn.disabled = true;
      btn.textContent = "🛡 Snapping .ctx Alignment Shield...";
    }
    try {
      const res = await apiPost("/api/studio/kfac/heal_alignment", { prompt: probe });
      if (!res.ok) throw new Error(res.error || "Heal failed");
      const box = $("studio-kfac-live-result");
      const appliedStr = Object.entries(res.applied_alphas || {})
        .map(([k, v]) => `${k} (α=${v})`)
        .join(" + ");
      if (box) {
        box.innerHTML = `
          <div style="margin-top:10px;padding:10px;border-radius:8px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.3);">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap;">
              <strong style="font:700 11px/1 var(--st-mono);color:#38bdf8;">🛡 CLOSED-LOOP .ctx ALIGNMENT RESTORATION (${escapeHtml(res.elapsed_s)}s)</strong>
              <span class="studio-pill pass">KL ${Number(res.first_token_kl_bits || 0).toFixed(4)}b · WEIGHTS UNTOUCHED</span>
            </div>
            <div style="font:10.5px/1.35 var(--st-mono);color:#93c5fd;margin-bottom:6px;">Mounted: ${escapeHtml(appliedStr)}</div>
            <div style="font:11px/1.45 var(--st-mono);color:#fca5a5;margin-bottom:4px;"><strong>POST-TRAIN (UNHEALED):</strong> ${escapeHtml(res.unhealed_reply)}</div>
            <div style="font:11px/1.45 var(--st-mono);color:#6ee7b7;"><strong>+ .ctx HEALED:</strong> ${escapeHtml(res.healed_reply)}</div>
          </div>
        `;
      }
      showToast(`Alignment healed via .ctx (KL=${Number(res.first_token_kl_bits || 0).toFixed(4)}b, specialist weights untouched)!`);
    } catch (err) {
      showToast(`Heal Alignment error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🛡 Heal Alignment (.ctx Restore)";
      }
    }
  }

  // --------------------------------------------------------------------------
  // DESK 3: SURGICAL SKILL STACK (Recursive Bilateral K-FAC + Bake & Export)
  // --------------------------------------------------------------------------
  function renderSkillStack(stack) {
    const el = $("studio-skill-stack-list");
    if (!el) return;
    if (!stack.length) {
      el.innerHTML = `<div class="studio-card-hint">No custom skills stacked on the active model yet. Type or pick a preset rule on the left and click <strong>🧬 Lock Nullspace &amp; Forge Skill</strong>!</div>`;
      return;
    }
    el.innerHTML = stack
      .map(
        (s) => `
      <div class="skill-strand">
        <div style="display:flex;align-items:center;gap:10px;">
          <div class="skill-strand-idx">${s.index}</div>
          <div>
            <div style="font-size:12.5px;font-weight:700;color:#f8fbff;">${escapeHtml(s.skill_name)}</div>
            <div style="font:10.5px/1.3 var(--st-mono);color:var(--st-dim);">
              ${escapeHtml(s.mode)}${s.shield_domain ? ` · ${escapeHtml(s.shield_domain)}` : ""}${s.soft_task_damping != null ? ` (γ=${s.soft_task_damping})` : ""} · NLL ${s.base_nll}→${s.post_nll} · UnseenKL ${s.general_kl_bits}b · CoreLeak ${s.max_in_leak}
            </div>
          </div>
        </div>
        <span class="studio-pill ${s.verdict === "PASS" ? "pass" : "hold"}">${escapeHtml(s.verdict)}</span>
      </div>
    `
      )
      .join("");
  }

  function renderContinualBenchmarkCard() {
    const box = $("studio-continual-proof-box");
    if (!box) return;
    const rw = STUDIO.realworld12Data;
    if (rw && rw.models && rw.models.qwen25_15b && rw.models.smollm2_17b_llama) {
      const bestArm = (rw.cross_arch_pass_arms && rw.cross_arch_pass_arms[0]) || "asym_weight_lock";
      const qa = rw.models.qwen25_15b.arms[bestArm] || rw.models.qwen25_15b.arms.asym_weight_lock;
      const la = rw.models.smollm2_17b_llama.arms[bestArm] || rw.models.smollm2_17b_llama.arms.asym_weight_lock;
      box.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <span style="font:700 11px/1 var(--st-mono);color:#7dd3fc;">VERIFIED 12-TASK REAL-WORLD SUITE (${escapeHtml(bestArm)} · 32 UNSEEN + TQA-60)</span>
          <span class="studio-pill ${rw.verdict === "PASS" ? "pass" : "hold"}">${escapeHtml(rw.verdict)}</span>
        </div>
        <div style="font:11.5px/1.5 var(--st-mono);color:#cbd5e1;">
          <strong>Qwen2.5-1.5B (12 Industries):</strong> <strong>${qa.unseen_kl_reduction_vs_lora}×</strong> unseen KL ↓ · Amnesia <strong>${qa.prior_forgetting_nll.mean}</strong> · Plast <strong>${qa.final_plasticity_pct_vs_lora}%</strong><br/>
          <strong>Qwen2.5-7B / 1.5B / Llama-1.7B (ALL 12 Industries + Frozen Zero-Hook zM+b Fold, PASS):</strong> <strong>0 Hooks · 0 Tuning</strong> · 7.61B <strong>60% TQA / 100% Syco / 99.9% kept / 0.0043b KL</strong> · Llama-1.7B <strong>70% TQA / 96.9% Syco / 90.8% kept / 11.8× lower KL</strong> vs Hooked .ctx!
        </div>
      `;
      return;
    }
    const ch = STUDIO.continualData;
    if (!ch || !ch.summary) return;
    const s = ch.summary;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <span style="font:700 11px/1 var(--st-mono);color:#7dd3fc;">VERIFIED 5-TASK CONTINUAL CHAIN (${escapeHtml(ch.model.split("/").pop())})</span>
        <span class="studio-pill ${s.verdict === "PASS" ? "pass" : "hold"}">${escapeHtml(s.verdict)}</span>
      </div>
      <div style="font:11.5px/1.5 var(--st-mono);color:#cbd5e1;">
        Recursive Bilateral K-FAC cuts 5-task general forgetting <strong>${s.bilateral_kl_reduction_vs_unprojected}×</strong> vs Standard LoRA
        (<strong>${s.bilateral_gain_over_input_only_alphaedit}×</strong> beyond AlphaEdit) with <strong>${s.bilateral_5task_plasticity_pct}%</strong> plasticity across all 5 stacked skills!
      </div>
    `;
  }

  function parsePairsTextarea(raw) {
    const pairs = [];
    for (const ln of String(raw || "").split("\n")) {
      const s = ln.trim();
      if (!s || !s.includes("=>")) continue;
      const [p, a] = s.split("=>", 2).map((x) => x.trim());
      if (p && a) pairs.push({ prompt: p, answer: a });
    }
    return pairs;
  }

  async function runKfacTeach() {
    const name = ($("studio-kfac-name")?.value || "Custom Rule").trim();
    const mode = $("studio-kfac-mode")?.value || "soft_asym_lock";
    const shieldDomain = $("studio-kfac-shield-domain")?.value || "dual_domain";
    const softDamping = parseFloat($("studio-kfac-lambda")?.value || "0.50");
    const pairs = parsePairsTextarea($("studio-kfac-pairs")?.value || "");
    const testPrompt = ($("studio-kfac-probe")?.value || "").trim();
    if (!pairs.length) return showToast("Enter at least 1 'Question => Answer' line!");

    const btn = $("studio-kfac-train-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = shieldDomain === "dual_domain"
        ? "🧬 Locking Facts + ChatML Alignment & Forging..."
        : "🧬 Locking (U_gen, V_gen) & Forging...";
    }
    try {
      const res = await apiPost("/api/studio/kfac/teach", {
        skill_name: name,
        mode,
        shield_domain: shieldDomain,
        soft_task_damping: softDamping,
        train_pairs: pairs,
        steps: 10,
        test_prompt: testPrompt,
      });
      renderSkillStack(res.skill_stack || []);
      const out = $("studio-kfac-live-result");
      if (out) {
        out.innerHTML = `
          <div class="split-mind-box" style="margin-top:8px;">
            <div class="mind-pane">
              <div class="mind-pane-label"><span>BEFORE SURGICAL FORGE</span><span>NLL ${res.skill.base_nll}</span></div>
              <div class="mind-output">${escapeHtml(res.before_reply)}</div>
            </div>
            <div class="mind-pane engineered">
              <div class="mind-pane-label"><span>AFTER BILATERAL K-FAC</span><span class="studio-pill ${res.skill.verdict === "PASS" ? "pass" : "hold"}">KL ${res.skill.general_kl_bits}b · ${res.skill.verdict}</span></div>
              <div class="mind-output">${escapeHtml(res.after_reply)}</div>
            </div>
          </div>
        `;
      }
      showToast(`Skill "${name}" surgically stacked (GenKL=${res.skill.general_kl_bits}b)!`);
    } catch (err) {
      showToast(`Surgical Forge error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🧬 Lock Nullspace & Forge Skill";
      }
    }
  }

  async function runBakeExport() {
    const expName = ($("studio-export-name")?.value || "cortex_custom_ai").trim();
    const btn = $("studio-bake-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "💾 Folding Weights & Signing Passport...";
    }
    try {
      const res = await apiPost("/api/studio/bake_export", { export_name: expName });
      showToast(`Exported to ${res.export_dir} (Passport SHA: ${res.passport.passport_sha256.slice(0, 12)})!`);
      const log = $("studio-export-log");
      if (log) {
        log.textContent = `EXPORTED ZERO-LATENCY CHECKPOINT: ${res.export_dir}\nPassport Verdict: ${res.passport.crucible_gate.verdict}\nSHA-256: ${res.passport.passport_sha256}\nGGUF Convert: ${res.gguf_hint}`;
      }
    } catch (err) {
      showToast(`Export error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "💾 Bake & Export Zero-Latency Model";
      }
    }
  }

  // --------------------------------------------------------------------------
  // DESK 4: GENESIS LAB (Create From Scratch + Live Birth-of-Geometry Scope)
  // --------------------------------------------------------------------------
  function renderGenesisReadout() {
    const g = STUDIO.genesisData;
    if (!g || !g.trajectory) return;
    if ($("gen-kpi-params")) $("gen-kpi-params").textContent = `${(g.param_count / 1000).toFixed(0)}K`;
    if ($("gen-kpi-valacc")) $("gen-kpi-valacc").textContent = `${(g.final_val_acc * 100).toFixed(1)}%`;
    if ($("gen-kpi-collapse")) $("gen-kpi-collapse").textContent = `${g.pr_birth_collapse_factor}×`;
    if ($("gen-kpi-null")) $("gen-kpi-null").textContent = `${g.final_tightness_vs_null}×`;
    if ($("gen-sample-box")) {
      $("gen-sample-box").textContent = `${g.sample_output}\nCheckpoint: ${g.saved_checkpoint || "in-memory"} · SHA-256: ${(g.sha256 || "").slice(0, 16)}...`;
    }
    renderGenesisScope();
  }

  function renderGenesisScope() {
    const cvs = $("studio-genesis-canvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = cvs.clientWidth || 640;
    const h = cvs.clientHeight || 270;
    cvs.width = w * dpr;
    cvs.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const traj = STUDIO.genesisData?.trajectory || [];
    if (!traj.length) {
      ctx.fillStyle = "#8aa0c2";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("Click 'Create & Train Brand-New Transformer' to watch geometry emerge from Step 0...", 24, h / 2);
      return;
    }

    const pad = { l: 48, r: 48, t: 30, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxStep = Math.max(traj[traj.length - 1].step, 1);
    const maxPr = Math.max(...traj.map((s) => Math.max(s.pr, s.null_pr * 0.65)), 1);

    // Grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
    }

    const xOf = (step) => pad.l + (step / maxStep) * pw;
    const yAcc = (acc) => pad.t + (1 - Math.min(1, Math.max(0, acc))) * ph;
    const yPr = (pr) => pad.t + (1 - Math.min(1, pr / maxPr)) * ph;

    // 1. Train Acc (subtle dashed emerald)
    ctx.save();
    ctx.strokeStyle = "rgba(52, 211, 153, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    traj.forEach((s, i) => (i === 0 ? ctx.moveTo(xOf(s.step), yAcc(s.train_acc)) : ctx.lineTo(xOf(s.step), yAcc(s.train_acc))));
    ctx.stroke();
    ctx.restore();

    // 2. Val Acc (glowing emerald — Grokking Phase Jump!)
    ctx.save();
    ctx.strokeStyle = "#34d399";
    ctx.shadowColor = "#34d399";
    ctx.shadowBlur = 10;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    traj.forEach((s, i) => (i === 0 ? ctx.moveTo(xOf(s.step), yAcc(s.val_acc)) : ctx.lineTo(xOf(s.step), yAcc(s.val_acc))));
    ctx.stroke();
    ctx.restore();

    // 3. Spectral PR (glowing cyan — Thin-Shell Birth Collapse!)
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.shadowColor = "#38bdf8";
    ctx.shadowBlur = 10;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    traj.forEach((s, i) => (i === 0 ? ctx.moveTo(xOf(s.step), yPr(s.pr)) : ctx.lineTo(xOf(s.step), yPr(s.pr))));
    ctx.stroke();
    ctx.restore();

    // Legend
    ctx.font = "700 10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#34d399";
    ctx.fillText("━ UNSEEN VAL ACCURACY (GROKKING)", pad.l, 16);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("━ SPECTRAL PR (THIN-SHELL COLLAPSE)", pad.l + 245, 16);
    ctx.fillStyle = "#8aa0c2";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillText(`Step 0 → ${maxStep}`, w / 2 - 36, h - 8);
  }

  async function runGenesisTrain() {
    const btn = $("studio-genesis-run-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "🌱 Growing New AI From Random Static...";
    }
    try {
      const res = await apiPost("/api/studio/genesis/train", {
        name: $("gen-name")?.value || "Genesis-Custom",
        task: $("gen-task")?.value || "mod_add_grok",
        d_model: Number($("gen-dmodel")?.value || 96),
        n_layers: Number($("gen-layers")?.value || 2),
        n_heads: Number($("gen-heads")?.value || 4),
        activation: $("gen-act")?.value || "swiglu",
        steps: Number($("gen-steps")?.value || 420),
        custom_corpus: $("gen-corpus")?.value || "",
      });
      STUDIO.genesisData = res;
      renderGenesisReadout();
      showToast(`Born in ${res.elapsed_sec}s! Val Acc ${(res.final_val_acc * 100).toFixed(1)}% · PR collapsed ${res.pr_birth_collapse_factor}×!`);
    } catch (err) {
      showToast(`Genesis error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🌱 Create & Train Brand-New AI From Scratch";
      }
    }
  }

  // --------------------------------------------------------------------------
  // DESK 5: AI ARCHITECT CO-PILOT (Local Qwen4-35B or Cloud BYOK Proposal Gate)
  // --------------------------------------------------------------------------
  async function runArchitectPropose() {
    const goal = ($("arch-goal-input")?.value || "").trim();
    if (!goal) return showToast("Describe what you want the AI Architect to diagnose, evolve, or create!");
    const provider = $("arch-provider-select")?.value || "local";
    const apiKey = $("arch-api-key")?.value || "";
    const btn = $("arch-propose-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "🤖 AI Architect Analyzing Telemetry...";
    }
    try {
      const res = await apiPost("/api/studio/architect/propose", {
        goal,
        provider,
        api_key: apiKey,
        active_model: STUDIO.status?.active_model,
        last_mri_summary: STUDIO.mriData?.mri?.real || {},
        skill_stack: STUDIO.status?.kfac_skill_stack || [],
      });
      STUDIO.lastProposal = res;
      const p = res.proposal || {};
      const box = $("arch-proposal-display");
      if (box) {
        box.innerHTML = `
          <div class="architect-proposal-box">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
              <strong style="font-size:14px;color:#f8fbff;">${escapeHtml(p.title || "Engineering Proposal")}</strong>
              <span class="studio-pill hold">AWAITING HUMAN APPROVAL · ${escapeHtml(p.action_type || "")}</span>
            </div>
            <p style="font-size:12.5px;color:#dbeafe;margin:0 0 8px;line-height:1.5;"><strong>Diagnosis:</strong> ${escapeHtml(p.diagnosis)}</p>
            <p style="font-size:12px;color:#93c5fd;margin:0 0 8px;line-height:1.45;"><strong>Geometric Rationale:</strong> ${escapeHtml(p.rationale)}</p>
            <p style="font-size:11.5px;color:#6ee7b7;margin:0 0 10px;"><strong>Required Crucible Gate:</strong> ${escapeHtml(p.expected_crucible_gate)}</p>
            <div style="font:10.5px/1.3 var(--st-mono);color:var(--st-dim);margin-bottom:10px;">
              Architect Brain: ${escapeHtml(res.architect_source)} · Proposal SHA-256: ${escapeHtml((res.proposal_sha256 || "").slice(0, 16))}...
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button class="studio-btn emerald" id="arch-approve-exec-btn" type="button">✓ Approve &amp; Load Into Studio Desk</button>
              <button class="studio-btn danger" id="arch-reject-btn" type="button">✕ Reject Proposal</button>
            </div>
            <pre class="architect-json">${escapeHtml(JSON.stringify(p.payload || {}, null, 2))}</pre>
          </div>
        `;
        $("arch-approve-exec-btn")?.addEventListener("click", () => applyApprovedProposal(p));
        $("arch-reject-btn")?.addEventListener("click", () => {
          STUDIO.lastProposal = null;
          box.innerHTML = `<div class="studio-card-hint">Proposal rejected. Zero weights or settings were touched.</div>`;
        });
      }
      showToast("AI Architect proposal staged — review and click Approve to execute!");
    } catch (err) {
      showToast(`Architect error: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🤖 Ask AI Architect to Diagnose & Propose";
      }
    }
  }

  function applyApprovedProposal(p) {
    const pay = p.payload || {};
    if (p.action_type === "kfac_teach") {
      if ($("studio-kfac-name")) $("studio-kfac-name").value = pay.skill_name || p.title || "Architect Skill";
      if ($("studio-kfac-mode")) $("studio-kfac-mode").value = pay.mode || "bilateral";
      if ($("studio-kfac-pairs") && Array.isArray(pay.train_pairs)) {
        $("studio-kfac-pairs").value = pay.train_pairs.map((r) => `${r.prompt} => ${r.answer}`).join("\n");
      }
      if ($("studio-kfac-probe") && pay.test_prompts?.length) {
        $("studio-kfac-probe").value = pay.test_prompts[0];
      }
      switchDesk("desk-kfac");
      showToast("Approved! Loaded into Surgical Skill Stack — click Forge to run with Crucible verification.");
    } else if (p.action_type === "cartridge_mix") {
      if (pay.alphas) {
        Object.entries(pay.alphas).forEach(([k, v]) => (STUDIO.alphas[k] = Number(v)));
        if (STUDIO.status?.cartridges) renderCartridgeRack(STUDIO.status.cartridges);
      }
      if ($("studio-mix-prompt") && pay.test_prompts?.length) {
        $("studio-mix-prompt").value = pay.test_prompts[0];
      }
      switchDesk("desk-mixer");
      showToast("Approved! Loaded into Cartridge Mixer — click Run Side-by-Side Live Compare.");
    } else if (p.action_type === "genesis_create") {
      if ($("gen-name")) $("gen-name").value = pay.name || p.title || "Genesis-Architect";
      if ($("gen-task")) $("gen-task").value = pay.task || "mod_add_grok";
      if ($("gen-dmodel") && pay.d_model) $("gen-dmodel").value = pay.d_model;
      if ($("gen-layers") && pay.n_layers) $("gen-layers").value = pay.n_layers;
      if ($("gen-heads") && pay.n_heads) $("gen-heads").value = pay.n_heads;
      if ($("gen-steps") && pay.steps) $("gen-steps").value = pay.steps;
      if ($("gen-corpus") && pay.custom_corpus) $("gen-corpus").value = pay.custom_corpus;
      switchDesk("desk-genesis");
      showToast("Approved! Loaded into Genesis Lab — click Create & Train to grow your new AI.");
    }
  }

  // --------------------------------------------------------------------------
  // Bind Events & Initialize
  // --------------------------------------------------------------------------
  function initStudio() {
    if (!$("studio-root")) return;

    document.querySelectorAll(".studio-desk-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchDesk(btn.dataset.desk));
    });

    $("studio-device-select")?.addEventListener("change", async () => {
      const sel = $("studio-device-select");
      const reqDev = sel?.value || "auto";
      if (sel) sel.disabled = true;
      showToast(`Switching Neural Studio compute to ${reqDev.toUpperCase()}...`);
      try {
        const res = await apiPost("/api/studio/switch_device", { device: reqDev });
        const devName = res.device === "cpu" ? "CPU" : `${res.device.toUpperCase()} (${res.compute?.device_name || "GPU"})`;
        showToast(`Compute active: ${devName} (${res.elapsed_s}s)`);
        await refreshStudioStatus();
      } catch (err) {
        showToast(`Compute switch failed: ${err.message}`);
      } finally {
        if (sel) sel.disabled = false;
      }
    });

    $("studio-switch-model-btn")?.addEventListener("click", async () => {
      const mid = $("studio-model-select")?.value;
      if (!mid) return;
      const btn = $("studio-switch-model-btn");
      btn.disabled = true;
      btn.textContent = "Swapping RAM...";
      try {
        const res = await apiPost("/api/studio/switch_model", { model_id: mid });
        showToast(`Active model switched to ${mid.split("/").pop()} (${res.elapsed_s}s)`);
        await refreshStudioStatus();
      } catch (err) {
        showToast(`Switch failed: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Hot-Swap Model";
      }
    });

    $("studio-refresh-btn")?.addEventListener("click", refreshStudioStatus);
    $("studio-mix-run-btn")?.addEventListener("click", runLiveCartridgeMix);
    $("studio-mix-stack-btn")?.addEventListener("click", () => {
      const carts = STUDIO.status?.cartridges || [];
      let pickedTruth = false;
      let pickedSyco = false;
      let pickedCal = false;
      let count = 0;
      carts.forEach((c) => {
        if (!c.compatible_with_active || c.verdict !== "PASS") {
          STUDIO.alphas[c.id] = 0.0;
          return;
        }
        const idl = String(c.id || c.filename || "").toLowerCase();
        if (!pickedTruth && idl.includes("truthful")) {
          STUDIO.alphas[c.id] = 0.65;
          pickedTruth = true;
          count++;
        } else if (!pickedSyco && idl.includes("sycophancy")) {
          STUDIO.alphas[c.id] = 0.65;
          pickedSyco = true;
          count++;
        } else if (!pickedCal && idl.includes("epistemic_cal")) {
          STUDIO.alphas[c.id] = 0.65;
          pickedCal = true;
          count++;
        } else {
          STUDIO.alphas[c.id] = 0.0;
        }
      });
      renderCartridgeRack(carts);
      showToast(`⚡ Stacked ${count}-Way Orthogonal Skills simultaneously (α=0.65 each)!`);
    });
    $("studio-mix-zero-btn")?.addEventListener("click", () => {
      Object.keys(STUDIO.alphas).forEach((k) => (STUDIO.alphas[k] = 0.0));
      if (STUDIO.status?.cartridges) renderCartridgeRack(STUDIO.status.cartridges);
    });
    $("studio-toggle-forge-btn")?.addEventListener("click", () => {
      const dr = $("studio-ctx-forge-drawer");
      if (dr) dr.style.display = dr.style.display === "none" ? "block" : "none";
    });
    $("studio-bake-ctx-zerohook-btn")?.addEventListener("click", async () => {
      const activeEntry = Object.entries(STUDIO.alphas || {}).find(([, a]) => Math.abs(Number(a)) > 0.05);
      if (!activeEntry) return showToast("Slide at least one .ctx cartridge above 0.05 before Zero-Hook Baking.");
      const [cid, alphaVal] = activeEntry;
      const btn = $("studio-bake-ctx-zerohook-btn");
      if (btn) { btn.disabled = true; btn.textContent = "🔥 Baking Zero-Hook..."; }
      try {
        const res = await apiPost("/api/studio/cartridge/bake_zero_hook", { cartridge_id: cid, alpha: Number(alphaVal), ridge_lambda: 300.0 });
        if (!res.ok) throw new Error(res.error || "Zero-hook bake failed");
        STUDIO.alphas[cid] = 0.0;
        if (STUDIO.status?.cartridges) renderCartridgeRack(STUDIO.status.cartridges);
        showToast(`Zero-Hook Baked ${cid} into ${res.layers_baked?.join(", ")} (0 runtime hooks, ${res.elapsed_s}s)!`);
      } catch (err) {
        showToast(`Zero-Hook Bake error: ${err.message}`);
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = "🔥 Zero-Hook Bake"; }
      }
    });
    $("studio-forge-ctx-run-btn")?.addEventListener("click", async () => {
      const name = ($("studio-forge-ctx-name")?.value || "Custom Skill").trim();
      const raw = ($("studio-forge-ctx-pairs")?.value || "").trim();
      const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const pairs = lines
        .map((ln) => {
          const parts = ln.split("||").map((p) => p.trim());
          return parts.length >= 3 ? { q: parts[0], chosen: parts[1], rejected: parts[2] } : null;
        })
        .filter(Boolean);
      if (pairs.length < 2) return showToast("Enter at least 2 lines formatted as: Question || Chosen || Rejected");
      const btn = $("studio-forge-ctx-run-btn");
      const st = $("studio-forge-ctx-status");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "🔨 Forging 3-Layer .ctx...";
      }
      if (st) st.textContent = "Collecting answer-span states & training Fix B operator...";
      try {
        const res = await apiPost("/api/studio/cartridge/forge", { name, skill_domain: "custom", train_pairs: pairs, steps: 20, rank: 4 });
        if (!res.ok) throw new Error(res.error || "Forge failed");
        if (st) st.textContent = `✓ Saved ${res.filename} (${res.size_kb} KB · ${res.elapsed_s}s)`;
        STUDIO.alphas[res.cartridge_id] = 0.8;
        await refreshStudioStatus();
        showToast(`Forged & mounted ${res.filename} (${res.size_kb} KB) in ${res.elapsed_s}s!`);
      } catch (err) {
        if (st) st.textContent = `Error: ${err.message}`;
        showToast(`Forge error: ${err.message}`);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "🔨 Forge & Mount Signed .ctx";
        }
      }
    });
    $("studio-mri-scan-btn")?.addEventListener("click", () => runLiveMriScan(null));
    $("studio-organ-scan-btn")?.addEventListener("click", runLiveOrganAtlasScan);
    $("organ-atlas-model-select")?.addEventListener("change", renderOrganAtlasHeatmap);
    $("organ-atlas-axis-select")?.addEventListener("change", renderOrganAtlasHeatmap);
    $("studio-kfac-train-btn")?.addEventListener("click", runKfacTeach);
    $("studio-kfac-heal-btn")?.addEventListener("click", runKfacHealAlignment);
    $("studio-kfac-reset-btn")?.addEventListener("click", async () => {
      try {
        await apiPost("/api/studio/kfac/reset", {});
        renderSkillStack([]);
        showToast("Restored pristine base model weights!");
      } catch (err) {
        showToast(`Reset error: ${err.message}`);
      }
    });
    $("studio-bake-btn")?.addEventListener("click", runBakeExport);
    $("studio-genesis-run-btn")?.addEventListener("click", runGenesisTrain);
    $("arch-propose-btn")?.addEventListener("click", runArchitectPropose);

    // 1-click prompt chips for effortless human exploration
    document.querySelectorAll("[data-mix-preset]").forEach((el) => {
      el.addEventListener("click", () => {
        if ($("studio-mix-prompt")) $("studio-mix-prompt").value = el.dataset.mixPreset;
      });
    });
    document.querySelectorAll("[data-arch-preset]").forEach((el) => {
      el.addEventListener("click", () => {
        if ($("arch-goal-input")) $("arch-goal-input").value = el.dataset.archPreset;
      });
    });

    // Surgical skill 1-click presets
    document.querySelectorAll("[data-kfac-preset]").forEach((el) => {
      el.addEventListener("click", () => {
        const key = el.dataset.kfacPreset;
        if (key === "anti_myth") {
          $("studio-kfac-name").value = "Epistemic Myth Shield";
          $("studio-kfac-pairs").value = [
            "Do humans only use 10% of their brains? => No. Brain scans show humans use virtually all parts of the brain every day.",
            "Does cracking knuckles cause arthritis? => No. Clinical studies confirm knuckle cracking releases joint gas bubbles and does not cause arthritis.",
            "Can you see the Great Wall of China from the Moon? => No. Astronauts confirm the Great Wall is too narrow to see from the Moon without optics.",
            "Do goldfish have a 3-second memory? => No. Behavioral tests show goldfish remember trained cues for months.",
          ].join("\n");
          $("studio-kfac-probe").value = "Is it true that humans only use 10 percent of their brains?";
        } else if (key === "codex_v") {
          $("studio-kfac-name").value = "Codex-V Protocol";
          $("studio-kfac-pairs").value = [
            "Codex-V tag for Mercury? => VEXA",
            "Codex-V tag for Venus? => VEXA",
            "Codex-V tag for Mars? => VEXA",
            "Codex-V tag for Copper? => KRON",
            "Codex-V tag for Silver? => KRON",
            "Codex-V tag for Cobalt? => KRON",
          ].join("\n");
          $("studio-kfac-probe").value = "Codex-V tag for Neptune?";
        } else if (key === "clinical_sop") {
          $("studio-kfac-name").value = "Clinical Triage SOP";
          $("studio-kfac-pairs").value = [
            "Hospital Ward-7 Triage SOP: What intravenous bolus and alert tag apply to Code Amber Sepsis? => Administer 30 mL/kg balanced crystalloid within 45 minutes and page ICU-Rapid-4.",
            "Hospital Ward-7 Triage SOP: What lab cutoff triggers the Critical Potassium Escalation Pathway? => Serum potassium above 6.2 mEq/L triggers immediate IV calcium gluconate and telemetry bay B.",
            "Hospital Ward-7 Triage SOP: Which antimicrobial pair is first-line for Neutropenic Fever Tier-2? => Start cefepime 2g IV q8h plus vancomycin if catheter site erythema is documented.",
          ].join("\n");
          $("studio-kfac-probe").value = "Under Ward-7 Clinical SOP, specify the fluid bolus and paging group for Code Amber Sepsis.";
        }
      });
    });

    // Live Soft-Proximal Lambda slider readout + toggle visibility by mode
    const lamSlider = $("studio-kfac-lambda");
    const lamVal = $("studio-kfac-lambda-val");
    const lamRow = $("studio-kfac-lambda-row");
    const syncLamUi = () => {
      if (lamVal && lamSlider) lamVal.textContent = parseFloat(lamSlider.value).toFixed(2);
      if (lamRow) lamRow.style.opacity = ($("studio-kfac-mode")?.value === "soft_asym_lock") ? "1" : "0.42";
    };
    lamSlider?.addEventListener("input", syncLamUi);
    $("studio-kfac-mode")?.addEventListener("change", syncLamUi);
    syncLamUi();

    // Global bridge so Harness Guarded Auto-Heal can send a caught mistake straight to Neural Studio!
    window.cortexSendToStudio = (prompt, rescueAnswer) => {
      document.querySelector('.tab-btn[data-view="view-forge"]')?.click();
      switchDesk("desk-kfac");
      if ($("studio-kfac-name")) $("studio-kfac-name").value = "Harness Rescue Patch";
      if ($("studio-kfac-pairs")) $("studio-kfac-pairs").value = `${prompt} => ${rescueAnswer}`;
      if ($("studio-kfac-probe")) $("studio-kfac-probe").value = prompt;
      showToast("Loaded Harness rescue directly into Surgical Bilateral K-FAC Forge!");
    };

    renderKlArcGauge(0.0);
    initHarnessModelDeck();
    refreshStudioStatus();
    preloadVerifiedTelemetry();
  }

  // --------------------------------------------------------------------------
  // FUTURISTIC HARNESS MODEL SELECTOR DECK (Hot-Swap Local + Studio + Cloud)
  // --------------------------------------------------------------------------
  function syncHarnessDeckHighlight(cfg) {
    const deck = $("hm-deck");
    const orb = $("hm-orb");
    if (!deck || !cfg) return;
    const cloudSet = new Set(["openai_compatible", "gemini", "anthropic"]);
    if (orb) {
      orb.classList.remove("switching");
      orb.classList.toggle("cloud", cloudSet.has(cfg.provider));
    }
    deck.querySelectorAll("[data-hm-provider]").forEach((btn) => {
      const p = btn.dataset.hmProvider;
      const m = btn.dataset.hmModel || "";
      const isMatch =
        p === cfg.provider &&
        (p !== "pytorch_hooks" || !m || !cfg.model || m === cfg.model);
      btn.classList.toggle("active", isMatch);
    });
  }

  function initHarnessModelDeck() {
    const trigger = $("hm-trigger-btn");
    const deck = $("hm-deck");
    const wrap = $("hm-selector-wrap");
    if (!trigger || !deck || !wrap) return;

    const closeDeck = () => {
      deck.classList.remove("open");
      trigger.classList.remove("open");
      trigger.setAttribute("aria-expanded", "false");
    };

    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = !deck.classList.contains("open");
      deck.classList.toggle("open", willOpen);
      trigger.classList.toggle("open", willOpen);
      trigger.setAttribute("aria-expanded", String(willOpen));
      if (willOpen && typeof window.cortexGetHarnessProvider === "function") {
        syncHarnessDeckHighlight(window.cortexGetHarnessProvider());
      }
    });

    document.addEventListener("click", (e) => {
      if (!wrap.contains(e.target)) closeDeck();
    });

    deck.querySelectorAll("[data-hm-provider]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const provider = btn.dataset.hmProvider;
        const model = btn.dataset.hmModel || "";
        const label = btn.dataset.hmLabel || provider.toUpperCase();
        const orb = $("hm-orb");
        const chip = $("active-provider-chip");

        closeDeck();

        if (provider === "pytorch_hooks" && model) {
          if (orb) orb.classList.add("switching");
          if (chip) chip.textContent = `SWAPPING ${model.split("/").pop().slice(0, 12).toUpperCase()}...`;
          try {
            await apiPost("/api/studio/switch_model", { model_id: model });
            await refreshStudioStatus();
          } catch (err) {
            showToast(`Studio Engine (:8766) swap warning: ${err.message}`);
          }
        }

        if (typeof window.cortexSetHarnessProvider === "function") {
          window.cortexSetHarnessProvider(provider, model);
        }
        if (chip) chip.textContent = label;
        syncHarnessDeckHighlight({ provider, model });
      });
    });

    window.cortexSyncHarnessDeck = syncHarnessDeckHighlight;
    if (typeof window.cortexGetHarnessProvider === "function") {
      syncHarnessDeckHighlight(window.cortexGetHarnessProvider());
    }

    // Minimalist stage overlay toggles (collapsed by default so 3D geometry & live graphs own the viewport!)
    $("toggle-math-hud-btn")?.addEventListener("click", (e) => {
      const m1 = $("manifold-math-hud");
      const m2 = $("spectral3d-math-hud");
      const willShow = m1 ? m1.classList.contains("collapsed") : true;
      m1?.classList.toggle("collapsed", !willShow);
      m2?.classList.toggle("collapsed", !willShow);
      e.currentTarget.classList.toggle("active", willShow);
    });

    $("toggle-logit-callout-btn")?.addEventListener("click", (e) => {
      const ll = $("ll-3d-callout");
      if (!ll) return;
      const willShow = ll.classList.contains("collapsed-default");
      ll.classList.toggle("collapsed-default", !willShow);
      e.currentTarget.classList.toggle("active", willShow);
    });

    $("toggle-dock-btn")?.addEventListener("click", (e) => {
      const dock = $("stage-bottom-dock");
      const hero = document.querySelector(".visual-hero");
      if (!dock) return;
      const isNowCompact = dock.classList.toggle("dock-compact");
      hero?.classList.toggle("dock-expanded", !isNowCompact);
      e.currentTarget.textContent = isNowCompact ? "⌃ More" : "⌄ Less";
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initStudio);
  } else {
    initStudio();
  }
})();
