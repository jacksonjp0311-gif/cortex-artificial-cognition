/* ============================================================================
 * CORTEX PulseFlow — Futuristic Device Management & Live AI Testing Telemetry
 * ============================================================================
 * Live human cockpit + AI-agent-readable monitor powered by:
 *   GET  /api/system/pulseflow/status
 *   GET  /api/system/pulseflow/history
 *   GET  /api/system/pulseflow/agent_brief
 *   POST /api/system/pulseflow/canary
 */
(() => {
  "use strict";

  const POLL_MS = 2500;
  let pollTimer = null;
  let lastStatus = null;

  const $ = (id) => document.getElementById(id);

  function fmt(v, d = 1) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—";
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

  function directiveTheme(dir) {
    if (dir === "GREEN_NOMINAL") return { cls: "pf-dir-green", color: "#10b981", label: "GREEN · NOMINAL" };
    if (dir === "PACE_DWELL") return { cls: "pf-dir-amber", color: "#f59e0b", label: "PACE · BOUNDED DWELL" };
    if (dir === "OFFLOAD_SOLVE_CPU") return { cls: "pf-dir-amber", color: "#f97316", label: "TDR GUARD · CPU OFFLOAD" };
    if (dir === "CLEAR_VRAM_CONTENTION") return { cls: "pf-dir-red", color: "#ef4444", label: "CONTENTION · CLEAR RAM" };
    return { cls: "pf-dir-red", color: "#ef4444", label: dir || "FAULT · HALT" };
  }

  function renderSlackRing(slackPct, directive) {
    const el = $("pf-slack-ring");
    if (!el) return;
    const pct = Math.max(0, Math.min(100, Number(slackPct) || 0));
    const theme = directiveTheme(directive);
    const r = 46;
    const circ = 2 * Math.PI * r;
    const dash = (pct / 100) * circ;
    el.innerHTML = `
      <svg viewBox="0 0 120 120" class="pf-ring-svg" role="img" aria-label="Homeostatic Slack ${pct}%">
        <circle cx="60" cy="60" r="${r}" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="10"/>
        <circle cx="60" cy="60" r="${r}" fill="none" stroke="${theme.color}" stroke-width="10"
                stroke-linecap="round" stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}"
                transform="rotate(-90 60 60)"/>
        <text x="60" y="56" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="800" font-family="JetBrains Mono, Consolas, monospace">${pct.toFixed(0)}%</text>
        <text x="60" y="73" text-anchor="middle" fill="#94a3b8" font-size="8.5" font-weight="700" letter-spacing="1.2">SLACK</text>
      </svg>`;
  }

  function renderOscilloscope(svgId, seriesA, seriesB, opts) {
    const svg = $(svgId);
    if (!svg) return;
    const W = 520;
    const H = 150;
    const padL = 38;
    const padR = 14;
    const padT = 14;
    const padB = 22;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const maxY = opts.maxY || 100;
    const minY = opts.minY || 0;

    const toPts = (arr) => {
      if (!arr || arr.length === 0) return "";
      const n = Math.max(arr.length - 1, 1);
      return arr
        .map((v, i) => {
          const x = padL + (pw * i) / n;
          const cl = Math.max(minY, Math.min(maxY, Number(v) || 0));
          const y = padT + ph * (1 - (cl - minY) / Math.max(maxY - minY, 1e-6));
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
    };

    let grid = "";
    for (let g = 0; g <= 4; g++) {
      const val = minY + ((maxY - minY) * g) / 4;
      const y = padT + ph * (1 - g / 4);
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3,3"/>`;
      grid += `<text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="9" font-family="JetBrains Mono, monospace">${Math.round(val)}${opts.unit || ""}</text>`;
    }

    let redline = "";
    if (typeof opts.redlineY === "number") {
      const ry = padT + ph * (1 - (opts.redlineY - minY) / Math.max(maxY - minY, 1e-6));
      redline = `
        <line x1="${padL}" y1="${ry.toFixed(1)}" x2="${W - padR}" y2="${ry.toFixed(1)}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="5,4"/>
        <text x="${W - padR - 4}" y="${(ry - 4).toFixed(1)}" text-anchor="end" fill="#f87171" font-size="9" font-weight="700" font-family="JetBrains Mono, monospace">${escapeHtml(opts.redlineLabel || "LIMIT")}</text>`;
    }

    const ptsA = toPts(seriesA);
    const ptsB = toPts(seriesB);
    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="${H}" rx="8" fill="rgba(2,6,23,0.72)"/>
      ${grid}
      ${redline}
      ${ptsB ? `<polyline fill="none" stroke="${opts.colorB || "#f59e0b"}" stroke-width="1.8" stroke-dasharray="4,3" points="${ptsB}"/>` : ""}
      ${ptsA ? `<polyline fill="none" stroke="${opts.colorA || "#38bdf8"}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" points="${ptsA}"/>` : ""}
      <text x="${padL}" y="${H - 6}" fill="#94a3b8" font-size="9" font-family="JetBrains Mono, monospace">${escapeHtml(opts.footer || "LIVE TELEMETRY")}</text>
    `;
  }

  function renderStatus(data) {
    lastStatus = data;
    const live = data.live || {};
    const mem = live.memory || {};
    const gpu = live.gpu || {};
    const homeo = live.homeostasis || {};
    const latest = data.latest_job_frame || {};
    const job = latest.job || {};
    const ctrl = latest.controller || {};
    const theme = directiveTheme(homeo.directive);

    // Topbar subtle PulseFlow pill update if present
    const miniSlack = $("pf-topbar-slack");
    if (miniSlack) {
      miniSlack.textContent = `${Math.round(homeo.homeostatic_slack_pct || 0)}%`;
      miniSlack.style.color = theme.color;
    }

    renderSlackRing(homeo.homeostatic_slack_pct, homeo.directive);

    const dirBadge = $("pf-directive-badge");
    if (dirBadge) {
      dirBadge.className = `pf-directive-badge ${theme.cls}`;
      dirBadge.textContent = theme.label;
    }
    if ($("pf-directive-reason")) $("pf-directive-reason").textContent = homeo.reason || "Observing computational ecosystem...";

    // Hardware gauges
    if ($("pf-ram-val")) $("pf-ram-val").textContent = `${fmt(mem.ram_used_gb, 1)} / ${fmt(mem.ram_total_gb, 1)} GB (${fmt(mem.ram_pct, 1)}%)`;
    if ($("pf-ram-bar")) $("pf-ram-bar").style.width = `${Math.min(100, mem.ram_pct || 0)}%`;
    if ($("pf-ram-free")) $("pf-ram-free").textContent = `${fmt(mem.ram_free_gb, 1)} GB free`;

    if ($("pf-gpu-name")) $("pf-gpu-name").textContent = `${gpu.gpu_name || "CPU"} (${(gpu.gpu_backend || "cpu").toUpperCase()})`;
    if ($("pf-vram-val")) $("pf-vram-val").textContent = gpu.gpu_available
      ? `${fmt(gpu.vram_alloc_gb, 2)} alloc · ${fmt(gpu.vram_total_gb, 1)} GB pool`
      : "CPU Fallback Active";
    if ($("pf-vram-bar")) $("pf-vram-bar").style.width = `${Math.min(100, gpu.vram_pct || 0)}%`;

    if ($("pf-comp-gb")) {
      const cg = Number(live.competing_ai_gb || 0);
      $("pf-comp-gb").textContent = `${cg.toFixed(1)} GB`;
      $("pf-comp-gb").style.color = cg >= 10 ? "#f87171" : "#34d399";
    }

    // Active Training / Testing Job Monitor
    if ($("pf-job-name")) $("pf-job-name").textContent = job.job_name || "Idle (No Active Governed Run)";
    if ($("pf-job-stage")) $("pf-job-stage").textContent = job.stage ? `${job.stage} · ${job.state || "RUNNING"}` : "STANDBY";
    const pct = Number(job.progress_pct || 0);
    if ($("pf-job-bar")) $("pf-job-bar").style.width = `${Math.max(0, Math.min(100, pct))}%`;
    if ($("pf-job-pct")) $("pf-job-pct").textContent = job.total_steps
      ? `Step ${job.step || 0} / ${job.total_steps} (${pct.toFixed(1)}%)`
      : `${pct.toFixed(1)}%`;

    const metricsEl = $("pf-job-metrics");
    if (metricsEl) {
      const m = job.metrics || {};
      const mPairs = Object.entries(m).map(([k, v]) => `<span class="pf-chip"><strong>${escapeHtml(k)}:</strong> ${escapeHtml(v)}</span>`);
      const kMs = latest.kernel_ms != null ? `<span class="pf-chip"><strong>pulse:</strong> ${fmt(latest.kernel_ms, 0)} ms</span>` : "";
      const dw = ctrl.dwell_events_total != null ? `<span class="pf-chip"><strong>dwells:</strong> ${ctrl.dwell_events_total}</span>` : "";
      const mx = ctrl.max_kernel_ms != null ? `<span class="pf-chip"><strong>peak kernel:</strong> ${fmt(ctrl.max_kernel_ms, 0)} ms</span>` : "";
      metricsEl.innerHTML = [kMs, mx, dw, ...mPairs].join("") || `<span class="pf-chip">Awaiting governed experiment pulse...</span>`;
    }

    // Competing Heavy Processes Table
    const tbody = document.querySelector("#pf-proc-table tbody");
    if (tbody) {
      const procs = live.heavy_processes || [];
      if (!procs.length) {
        tbody.innerHTML = `<tr><td colspan="4" style="color:#64748b;">No heavy compute processes detected (>512 MB).</td></tr>`;
      } else {
        tbody.innerHTML = procs
          .map((p) => {
            const tag = p.is_ai_competitor
              ? `<span class="pf-tag-warn">AI VRAM COMPETITOR</span>`
              : `<span class="pf-tag-ok">SYSTEM / WORKLOAD</span>`;
            return `<tr>
              <td class="mono">${escapeHtml(p.name)}</td>
              <td class="mono">${escapeHtml(p.pid)}</td>
              <td class="mono"><strong>${fmt(p.ram_gb, 2)} GB</strong></td>
              <td>${tag}</td>
            </tr>`;
          })
          .join("");
      }
    }

    // Live AI-Agent-Readable JSON Brief
    const briefEl = $("pf-agent-brief-json");
    if (briefEl && data.agent_brief) {
      briefEl.textContent = JSON.stringify(data.agent_brief, null, 2);
    }
  }

  function renderHistory(hist) {
    const frames = hist.frames || [];
    const slacks = frames.map((f) => f?.homeostasis?.homeostatic_slack_pct ?? 100);
    const pressures = frames.map((f) => (f?.homeostasis?.ecosystem_pressure ?? 0) * 100);
    const kernels = frames.map((f) => f?.kernel_ms ?? 0);
    const dwells = frames.map((f) => f?.controller?.dwell_applied_ms ?? 0);

    renderOscilloscope("pf-scope-homeo", slacks, pressures, {
      minY: 0,
      maxY: 100,
      unit: "%",
      colorA: "#38bdf8",
      colorB: "#f59e0b",
      footer: `CYAN: Homeostatic Slack % · AMBER DASHED: Ecosystem Pressure % (${frames.length} frames)`,
    });

    const maxK = Math.max(2000, ...kernels, 500);
    renderOscilloscope("pf-scope-kernel", kernels, dwells, {
      minY: 0,
      maxY: Math.ceil(maxK / 500) * 500,
      unit: "ms",
      colorA: "#a855f7",
      colorB: "#10b981",
      redlineY: 1800,
      redlineLabel: "WIN TDR GUARD (1800ms)",
      footer: `VIOLET: Kernel Pulse (ms) · EMERALD DASHED: PulseFlow Dwell (ms)`,
    });
  }

  async function refreshPulseFlow() {
    try {
      const [stRes, hRes] = await Promise.all([
        fetch("/api/system/pulseflow/status"),
        fetch("/api/system/pulseflow/history"),
      ]);
      if (stRes.ok) renderStatus(await stRes.json());
      if (hRes.ok) renderHistory(await hRes.json());
    } catch (err) {
      if ($("pf-directive-reason")) $("pf-directive-reason").textContent = `PulseFlow API offline: ${err.message}`;
    }
  }

  async function runCanaryNow() {
    const btn = $("pf-run-canary-btn");
    const out = $("pf-canary-result");
    if (btn) btn.disabled = true;
    if (out) out.textContent = "Running deterministic 256×256 GPU vs. CPU GEMM integrity canary...";
    try {
      const res = await fetch("/api/system/pulseflow/canary", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const doc = await res.json();
      if (out) {
        out.innerHTML = doc.ok
          ? `<span style="color:#34d399;font-weight:700;">PASS</span> · finite=${doc.finite} · max_abs_err=${doc.max_abs_err} · kernel=${doc.canary_ms} ms`
          : `<span style="color:#f87171;font-weight:700;">FAULT</span> · ${escapeHtml(doc.error || JSON.stringify(doc))}`;
      }
      await refreshPulseFlow();
    } catch (err) {
      if (out) out.textContent = `Canary error: ${err.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function startPolling() {
    if (pollTimer) clearInterval(pollTimer);
    refreshPulseFlow();
    pollTimer = setInterval(() => {
      const view = $("view-system");
      if (view && view.classList.contains("active")) {
        refreshPulseFlow();
      }
    }, POLL_MS);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const btnCanary = $("pf-run-canary-btn");
    if (btnCanary) btnCanary.addEventListener("click", runCanaryNow);
    const btnRefresh = $("pf-refresh-btn");
    if (btnRefresh) btnRefresh.addEventListener("click", refreshPulseFlow);
    const btnCopy = $("pf-copy-brief-btn");
    if (btnCopy) {
      btnCopy.addEventListener("click", () => {
        if (lastStatus?.agent_brief && navigator.clipboard) {
          navigator.clipboard.writeText(JSON.stringify(lastStatus.agent_brief, null, 2));
          btnCopy.textContent = "✓ Copied JSON";
          setTimeout(() => { btnCopy.textContent = "Copy AI Brief JSON"; }, 1400);
        }
      });
    }
    document.querySelectorAll('.tab-btn[data-view="view-system"]').forEach((b) => {
      b.addEventListener("click", () => setTimeout(refreshPulseFlow, 80));
    });
    startPolling();
  });
})();
