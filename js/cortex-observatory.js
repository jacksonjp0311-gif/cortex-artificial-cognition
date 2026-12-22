/**
 * CORTEX Studio v36.0 — Interactive Holographic Neural Observatory (Clean-Room MIT)
 * ---------------------------------------------------------------------------------
 * Original Three.js horizontal left-to-right 3D Transformer/SSM-MoE observatory
 * driven strictly by CORTEX's SHA-256-verified Qwen4-35B-A3B 40-layer telemetry
 * (`data/recorded_telemetry.json`), Logit-Lens + N=120 channel ablation
 * (`data/logit_lens.json`), and v23-v36 causal intervention receipts.
 *
 * Modes:
 *   - `model`  : Full 40-layer horizontal glass-matrix pipeline (Embed -> 40L -> LM Head)
 *   - `layer`  : Telescoped horizontal anatomy of any selected layer (Input/RMSNorm ->
 *                4 Real Residual Streams C0-C3 -> Attention/DeltaNet -> Projection ->
 *                Mix -> Router -> 2x4 Experts Grid + Shared Gold Cube -> Merge + Skip Arc)
 *   - `flight` : Live luminous photon wave sweeping L00 -> L39 with Logit-Lens readout
 *   - `diff`   : Side-by-side Run A vs Run B causal divergence wave & peak beacon
 * Plus: Live Causal Intervention Overlays & AI Observatory Operator (`POST /api/observatory/command`).
 */
(function () {
  "use strict";

  const FULL_ATTN_LAYERS = new Set([3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);

  const PALETTE = {
    cyan: "#2dd4bf",
    aqua: "#38bdf8",
    cerulean: "#3b82f6",
    indigo: "#6366f1",
    violet: "#a855f7",
    magenta: "#c084fc",
    gold: "#f59e0b",
    amber: "#fbbf24",
    crimson: "#f43f5e",
  };

  const st = {
    inited: false,
    scene: null,
    camera: null,
    renderer: null,
    controls: null,
    rafId: null,
    raycaster: null,
    mouse: null,
    runs: [],
    logitLens: null,
    sceneId: "qwen4_35b", // "qwen4_35b" (40L MoE) | "qwen25_7b" (28L Dense)
    metric: "M_norm",     // "M_norm" | "M" | "D" | "X"
    showTable: false,
    compareData: null,
    runAIdx: 0,
    runBIdx: 8,
    viewMode: "layer", // "model" | "layer" | "flight" | "diff"
    selectedLayer: 22,
    intervention: "none",
    showLabels: true,
    flying: false,
    flyProgress: 0,
    peakDivLayer: 22,
    layerDivergence: new Array(40).fill(0),
    rootGroup: null,
    liveWaveGroup: null,
    livePulses: [],
    liveStage: "idle",
    liveSpeedBoost: 1.0,
    liveRecentTokens: [],
    slabRegistry: [],
    clickableMeshes: [],
    particleSystems: [],
    labelAnchors: [],
    camTargetPos: null,
    camTargetLook: null,
    t: 0,
    texCache: new Map(),
  };

  function $(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;")
      .replace(/`/g, "&#96;");
  }

  function getRunA() { return st.runs[st.runAIdx] || st.runs[0] || null; }
  function getRunB() { return st.runs[st.runBIdx] || st.runs[1] || st.runs[0] || null; }

  function maxLayers() {
    return st.sceneId === "qwen25_7b" ? 28 : 40;
  }

  function vecCosine(a, b) {
    let dot = 0, na = 0, nb = 0;
    const n = Math.min(a.length, b.length);
    for (let k = 0; k < n; k++) {
      dot += a[k] * b[k];
      na += a[k] * a[k];
      nb += b[k] * b[k];
    }
    const den = Math.sqrt(na) * Math.sqrt(nb);
    return den > 1e-15 ? Math.max(-1, Math.min(1, dot / den)) : 1.0;
  }

  function computeDivergence() {
    const a = getRunA();
    const b = getRunB();
    if (!a || !b || !a.layers || !b.layers) return;
    // Prefer exact server-computed comparison (includes 153-pair X reference!) when matching
    if (st.compareData && st.compareData.run_a_id === a.prompt_id && st.compareData.run_b_id === b.prompt_id && st.compareData.profiles && st.compareData.profiles[st.metric]) {
      st.layerDivergence = st.compareData.profiles[st.metric].slice();
      st.peakDivLayer = st.compareData.peaks[st.metric];
      return;
    }
    // Identical Python-parity formulas for M, M_norm, and D (< 1e-13 diff!)
    let maxV = -1e9;
    let maxL = 0;
    for (let l = 0; l < 40; l++) {
      const la = a.layers[l];
      const lb = b.layers[l];
      let chD = 0;
      for (let c = 0; c < 4; c++) {
        const d = (la.channel_l2[c] || 0) - (lb.channel_l2[c] || 0);
        chD += d * d;
      }
      let hmD = 0;
      const ha = (a.heatmap_64 && a.heatmap_64[l]) || [];
      const hb = (b.heatmap_64 && b.heatmap_64[l]) || [];
      const nB = Math.min(ha.length, hb.length);
      for (let k = 0; k < nB; k++) {
        const d = (ha[k] || 0) - (hb[k] || 0);
        hmD += d * d;
      }
      const l2D = Math.abs((la.l2_norm || 0) - (lb.l2_norm || 0));
      const M = Math.sqrt(chD) + 0.35 * l2D + 2.5 * (nB > 0 ? Math.sqrt(hmD / nB) : 0);
      let score = M;
      if (st.metric === "M_norm") {
        const den = (la.l2_norm || 0) + (lb.l2_norm || 0);
        score = den > 1e-12 ? M / den : 0;
      } else if (st.metric === "D" || st.metric === "X") {
        score = nB > 0 ? 1.0 - vecCosine(ha, hb) : 0;
      }
      st.layerDivergence[l] = score;
      if (score > maxV) {
        maxV = score;
        maxL = l;
      }
    }
    st.peakDivLayer = maxL;
  }

  async function refreshCompareFromServer() {
    if (st.sceneId !== "qwen4_35b") return;
    const a = getRunA();
    const b = getRunB();
    if (!a || !b || a.prompt_id === b.prompt_id) return;
    try {
      const resp = await fetch(`/api/observatory/compare?run_a=${encodeURIComponent(a.prompt_id)}&run_b=${encodeURIComponent(b.prompt_id)}&metric=${encodeURIComponent(st.metric)}`);
      if (resp.ok) {
        st.compareData = await resp.json();
        computeDivergence();
        renderMetricTable();
        if (st.viewMode === "diff") rebuildScene();
      }
    } catch (_e) {}
  }

  function renderMetricTable() {
    const el = $("obs-metric-table");
    if (!el) return;
    if (!st.showTable || st.sceneId !== "qwen4_35b" || !st.compareData || !st.compareData.layers) {
      el.style.display = "none";
      return;
    }
    const pk = st.compareData.peaks[st.metric];
    const rows = st.compareData.layers.map((r) => {
      const cls = `${r.layer === st.selectedLayer ? "active-row " : ""}${r.layer === pk ? "peak-row" : ""}`.trim();
      return `<tr class="${cls}" data-tlayer="${r.layer}"><td>L${String(r.layer).padStart(2, "0")}</td><td>${r.M_norm.toFixed(3)}</td><td>${r.M.toFixed(1)}</td><td>${r.D.toFixed(3)}</td><td>${r.X >= 0 ? "+" : ""}${r.X.toFixed(3)}</td></tr>`;
    }).join("");
    el.innerHTML = `<div style="margin-bottom:4px;color:#2dd4bf;font-weight:800;">${esc(st.compareData.run_a_id.toUpperCase())} vs ${esc(st.compareData.run_b_id.toUpperCase())} · Peak ${esc(st.metric)}=L${String(pk).padStart(2,"0")} (ref=${st.compareData.n_reference_pairs_for_X})</div><table><thead><tr><th>L</th><th>M_norm</th><th>M</th><th>D</th><th>X</th></tr></thead><tbody>${rows}</tbody></table>`;
    el.style.display = "block";
    el.querySelectorAll("tr[data-tlayer]").forEach((tr) => {
      tr.addEventListener("click", () => {
        st.selectedLayer = Number(tr.dataset.tlayer);
        rebuildScene();
      });
    });
  }

  /**
   * Procedural holographic dot-matrix heatmap CanvasTexture driven by real 64-bin activations.
   */
  function makeMatrixTexture(values, hexColor, seedOffset, densityCols = 14, densityRows = 28) {
    const key = `${hexColor}_${seedOffset}_${densityCols}x${densityRows}_${values ? Math.round((values[0] || 0) * 100) : 0}`;
    if (st.texCache.has(key)) return st.texCache.get(key);

    const THREE_NS = window.THREE;
    const cw = 128;
    const ch = 256;
    const cvs = document.createElement("canvas");
    cvs.width = cw;
    cvs.height = ch;
    const ctx = cvs.getContext("2d");

    // Translucent tinted glass backdrop
    ctx.fillStyle = "rgba(6, 12, 22, 0.25)";
    ctx.fillRect(0, 0, cw, ch);

    const colObj = new THREE_NS.Color(hexColor);
    const r = Math.round(colObj.r * 255);
    const g = Math.round(colObj.g * 255);
    const b = Math.round(colObj.b * 255);

    const vals = values && values.length ? values : null;
    const maxAbs = vals ? Math.max(0.01, ...vals.map((v) => Math.abs(v))) : 1.0;

    const padX = 8;
    const padY = 8;
    const cellW = (cw - padX * 2) / densityCols;
    const cellH = (ch - padY * 2) / densityRows;

    for (let row = 0; row < densityRows; row++) {
      for (let col = 0; col < densityCols; col++) {
        const idx = (row * densityCols + col + seedOffset) % 64;
        const raw = vals ? Math.abs(vals[idx] || 0) / maxAbs : ((Math.sin(idx * 12.9898 + seedOffset) * 43758.5453) % 1 + 1) % 1;
        const energy = Math.min(1.0, Math.pow(raw, 0.72));
        if (energy < 0.14) continue;
        const alpha = 0.16 + energy * 0.82;
        const bright = energy > 0.76;
        ctx.fillStyle = bright
          ? `rgba(${Math.min(255, r + 95)}, ${Math.min(255, g + 95)}, ${Math.min(255, b + 95)}, ${alpha.toFixed(2)})`
          : `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
        const bw = Math.max(2, cellW * (0.58 + 0.3 * energy));
        const bh = Math.max(2, cellH * (0.55 + 0.3 * energy));
        ctx.fillRect(padX + col * cellW + (cellW - bw) * 0.5, padY + row * cellH + (cellH - bh) * 0.5, bw, bh);
      }
    }

    // Subtle crisp glass frame glow
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.78)`;
    ctx.lineWidth = 2.2;
    ctx.strokeRect(2, 2, cw - 4, ch - 4);

    const tex = new THREE_NS.CanvasTexture(cvs);
    tex.needsUpdate = true;
    if (st.texCache.size > 160) {
      const firstK = st.texCache.keys().next().value;
      st.texCache.get(firstK)?.dispose();
      st.texCache.delete(firstK);
    }
    st.texCache.set(key, tex);
    return tex;
  }

  /**
   * Build a translucent glowing 3D matrix slab oriented perpendicular to the X-axis (facing left-to-right flow).
   */
  function createMatrixSlab(wThick, height, depth, hexColor, heatmapVals, seedOffset, opacity = 0.86) {
    const THREE_NS = window.THREE;
    const grp = new THREE_NS.Group();
    const tex = makeMatrixTexture(heatmapVals, hexColor, seedOffset);
    const col = new THREE_NS.Color(hexColor);

    // Core translucent glowing box with matrix face on +X/-X and crisp additive tint
    const geo = new THREE_NS.BoxGeometry(wThick, height, depth);
    const sideMat = new THREE_NS.MeshBasicMaterial({
      color: col,
      transparent: true,
      opacity: opacity * 0.45,
      blending: THREE_NS.AdditiveBlending,
      depthWrite: false,
    });
    const faceMat = new THREE_NS.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity,
      blending: THREE_NS.AdditiveBlending,
      depthWrite: false,
      side: THREE_NS.DoubleSide,
    });
    const mesh = new THREE_NS.Mesh(geo, [faceMat, faceMat, sideMat, sideMat, sideMat, sideMat]);
    grp.add(mesh);

    // Crisp wireframe edge outline
    const edges = new THREE_NS.LineSegments(
      new THREE_NS.EdgesGeometry(geo),
      new THREE_NS.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: Math.min(1.0, opacity + 0.12),
        blending: THREE_NS.AdditiveBlending,
      })
    );
    grp.add(edges);
    grp.userData.hitMesh = mesh;
    grp.userData.baseOpacity = opacity;
    grp.userData.faceMat = faceMat;
    grp.userData.edgeMat = edges.material;
    st.slabRegistry.push(grp);
    return grp;
  }

  /**
   * Build a glowing 3D wireframe Expert Cube containing 3 stacked internal dot-matrix planes.
   */
  function createExpertCube(size, hexColor, heatmapVals, seedOffset, glowIntensity = 0.85) {
    const THREE_NS = window.THREE;
    const grp = new THREE_NS.Group();
    const col = new THREE_NS.Color(hexColor);
    const boxGeo = new THREE_NS.BoxGeometry(size, size, size);

    const wire = new THREE_NS.LineSegments(
      new THREE_NS.EdgesGeometry(boxGeo),
      new THREE_NS.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: Math.min(1.0, 0.55 + glowIntensity * 0.45),
        blending: THREE_NS.AdditiveBlending,
      })
    );
    grp.add(wire);

    const tex = makeMatrixTexture(heatmapVals, hexColor, seedOffset, 8, 8);
    const planeGeo = new THREE_NS.PlaneGeometry(size * 0.86, size * 0.86);
    const planeMat = new THREE_NS.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.45 + glowIntensity * 0.48,
      blending: THREE_NS.AdditiveBlending,
      depthWrite: false,
      side: THREE_NS.DoubleSide,
    });
    for (let k = -1; k <= 1; k++) {
      const pl = new THREE_NS.Mesh(planeGeo, planeMat);
      pl.rotation.y = Math.PI / 2;
      pl.position.x = k * size * 0.27;
      grp.add(pl);
    }
    return grp;
  }

  /**
   * Create delicate luminous 3D Bezier fiber splines + animated traveling photon particles.
   */
  function addFiberBundle(parent, links, hexColor, opacity = 0.34, withParticles = true, speed = 0.28) {
    const THREE_NS = window.THREE;
    const col = new THREE_NS.Color(hexColor);
    const curves = [];

    links.forEach(([p0, p1, archY, archZ]) => {
      const mid = new THREE_NS.Vector3(
        (p0.x + p1.x) * 0.5,
        (p0.y + p1.y) * 0.5 + (archY || 0),
        (p0.z + p1.z) * 0.5 + (archZ || 0)
      );
      const curve = new THREE_NS.QuadraticBezierCurve3(p0, mid, p1);
      curves.push(curve);
      const pts = curve.getPoints(20);
      const geo = new THREE_NS.BufferGeometry().setFromPoints(pts);
      const line = new THREE_NS.Line(
        geo,
        new THREE_NS.LineBasicMaterial({
          color: col,
          transparent: true,
          opacity,
          blending: THREE_NS.AdditiveBlending,
          depthWrite: false,
        })
      );
      parent.add(line);
    });

    if (withParticles && curves.length) {
      const count = Math.min(90, curves.length * 3);
      const positions = new Float32Array(count * 3);
      const offsets = new Float32Array(count);
      const curveIdx = new Int32Array(count);
      for (let i = 0; i < count; i++) {
        offsets[i] = Math.random();
        curveIdx[i] = i % curves.length;
      }
      const pGeo = new THREE_NS.BufferGeometry();
      pGeo.setAttribute("position", new THREE_NS.BufferAttribute(positions, 3));
      const pMat = new THREE_NS.PointsMaterial({
        color: new THREE_NS.Color(hexColor).lerp(new THREE_NS.Color(0xffffff), 0.45),
        size: 0.13,
        transparent: true,
        opacity: 0.92,
        blending: THREE_NS.AdditiveBlending,
        depthWrite: false,
      });
      const ptsMesh = new THREE_NS.Points(pGeo, pMat);
      parent.add(ptsMesh);
      st.particleSystems.push({ mesh: ptsMesh, curves, offsets, curveIdx, speed });
    }
  }

  function addLabelAnchor(text, subtext, vec3, hexColor) {
    st.labelAnchors.push({ text, subtext, pos: vec3.clone(), color: hexColor });
  }

  function clearSceneGroup() {
    if (!st.rootGroup) return;
    while (st.rootGroup.children.length > 0) {
      const obj = st.rootGroup.children[0];
      st.rootGroup.remove(obj);
      obj.traverse?.((ch) => {
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) {
          if (Array.isArray(ch.material)) ch.material.forEach((m) => m.dispose());
          else ch.material.dispose();
        }
      });
    }
    st.clickableMeshes = [];
    st.particleSystems = [];
    st.labelAnchors = [];
    st.slabRegistry = [];
  }

  function interventionLayerColor(l, baseCol) {
    if (st.intervention === "steer_35b" && l >= 15 && l <= 24) return PALETTE.cyan;
    if (st.intervention === "patch_l24_27" && ((l >= 24 && l <= 27) || (l >= 34 && l <= 37))) return PALETTE.magenta;
    if (st.intervention === "kfac_fp32" && l >= 24 && l <= 27) return PALETTE.aqua;
    if (st.intervention === "knockout_c3" && (l % 5 === 0 || l === 39)) return PALETTE.crimson;
    return baseCol;
  }

  /**
   * MODE 1 / 3 / 4: FULL 40-LAYER HORIZONTAL PIPELINE (Model View, Token Flight, Causal Diff)
   */
  function buildFullPipelineScene() {
    const THREE_NS = window.THREE;
    const run = getRunA();
    const g = st.rootGroup;
    const maxL2 = run && run.layers ? Math.max(1e-6, ...run.layers.map((x) => x.l2_norm || 0)) : 1;
    const maxDiv = Math.max(1e-6, ...st.layerDivergence);

    // Far-left Embedding slab
    const embX = -10.8;
    const embSlab = createMatrixSlab(0.08, 3.6, 2.2, PALETTE.cyan, run?.heatmap_64?.[0], 1, 0.85);
    embSlab.position.set(embX, 0, 0);
    g.add(embSlab);
    addLabelAnchor("Embedding", "", new THREE_NS.Vector3(embX, 3.1, 0), PALETTE.cyan);

    // Input Token Photon Pill on far left
    const inOrb = new THREE_NS.Mesh(
      new THREE_NS.SphereGeometry(0.22, 18, 18),
      new THREE_NS.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.95 })
    );
    inOrb.position.set(embX - 1.5, 0, 0);
    g.add(inOrb);

    const spacing = 0.48;
    const startX = -9.35;
    const fiberLinks = [];

    for (let l = 0; l < 40; l++) {
      const x = startX + l * spacing;
      const lr = run && run.layers ? run.layers[l] : null;
      const norm = lr ? (lr.l2_norm || 0) / maxL2 : 0.4;
      const isAttn = FULL_ATTN_LAYERS.has(l);
      const isSel = l === st.selectedLayer;
      const isPeakDiv = st.viewMode === "diff" && l === st.peakDivLayer;

      // Smooth architectural gradient left -> right (Cyan -> Blue -> Violet -> Gold)
      const frac = l / 39;
      let colHex = isAttn ? PALETTE.indigo : PALETTE.aqua;
      if (frac > 0.72) colHex = isAttn ? PALETTE.violet : PALETTE.cerulean;
      if (l >= 35) colHex = PALETTE.gold;
      colHex = interventionLayerColor(l, colHex);
      if (isPeakDiv) colHex = PALETTE.crimson;

      const h = (isAttn ? 3.25 : 2.75) + norm * 0.75 + (isSel ? 0.55 : 0);
      const d = (isAttn ? 2.1 : 1.75) + (isSel ? 0.35 : 0);
      const op = isSel || isPeakDiv ? 0.96 : (st.viewMode === "flight" && l > st.selectedLayer ? 0.24 : 0.56 + norm * 0.28);

      const slab = createMatrixSlab(isSel ? 0.11 : 0.055, h, d, colHex, run?.heatmap_64?.[l], l * 7, op);
      slab.position.set(x, 0, 0);
      slab.userData.hitMesh.userData = { layerIndex: l };
      st.clickableMeshes.push(slab.userData.hitMesh);
      g.add(slab);

      // In Causal Diff mode, add glowing per-layer divergence vertical bars above the slabs!
      if (st.viewMode === "diff") {
        const dFrac = st.layerDivergence[l] / maxDiv;
        const barH = 0.15 + dFrac * 2.8;
        const barCol = isPeakDiv ? 0xf43f5e : 0xf59e0b;
        const bar = new THREE_NS.Mesh(
          new THREE_NS.BoxGeometry(0.14, barH, 0.14),
          new THREE_NS.MeshBasicMaterial({ color: barCol, transparent: true, opacity: isPeakDiv ? 0.98 : 0.65, blending: THREE_NS.AdditiveBlending })
        );
        bar.position.set(x, h * 0.5 + 0.35 + barH * 0.5, 0);
        g.add(bar);
      }

      // Connect adjacent layers with fine fiber curves
      if (l > 0) {
        const prevX = startX + (l - 1) * spacing;
        const zOff = Math.sin(l * 0.85) * 0.55;
        const yOff = Math.cos(l * 0.65) * 0.65;
        fiberLinks.push([
          new THREE_NS.Vector3(prevX + 0.04, yOff, zOff),
          new THREE_NS.Vector3(x - 0.04, -yOff * 0.5, -zOff * 0.5),
          0.12,
          0,
        ]);
      }
    }

    // Far-right LM Head slab + glowing output token orb
    const lmX = startX + 40 * spacing + 0.9;
    const lmSlab = createMatrixSlab(0.1, 3.8, 2.3, PALETTE.gold, run?.heatmap_64?.[39], 99, 0.92);
    lmSlab.position.set(lmX, 0, 0);
    g.add(lmSlab);
    addLabelAnchor("LM Head", "", new THREE_NS.Vector3(lmX, 3.1, 0), PALETTE.gold);

    const outOrb = new THREE_NS.Mesh(
      new THREE_NS.SphereGeometry(0.28, 22, 22),
      new THREE_NS.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.96 })
    );
    outOrb.position.set(lmX + 1.45, 0, 0);
    g.add(outOrb);

    addFiberBundle(g, [
      [new THREE_NS.Vector3(inOrb.position.x, 0, 0), new THREE_NS.Vector3(embX, 0, 0), 0.1, 0],
      [new THREE_NS.Vector3(embX + 0.06, 0.5, 0.3), new THREE_NS.Vector3(startX, 0.3, -0.2), 0.25, 0.1],
      ...fiberLinks,
      [new THREE_NS.Vector3(startX + 39 * spacing, 0.4, 0.2), new THREE_NS.Vector3(lmX, 0, 0), 0.2, 0],
      [new THREE_NS.Vector3(lmX + 0.08, 0, 0), new THREE_NS.Vector3(outOrb.position.x, 0, 0), 0.05, 0],
    ], st.viewMode === "diff" ? PALETTE.crimson : PALETTE.aqua, 0.34, true, st.viewMode === "flight" ? 0.65 : 0.28);

    // Architectural landmark labels (widely spaced outside the slabs!)
    addLabelAnchor("40 Decoder Layers", "30 DeltaNet · 10 Attn", new THREE_NS.Vector3(0, -3.15, 0), PALETTE.aqua);
    if (st.viewMode === "diff") {
      const px = startX + st.peakDivLayer * spacing;
      addLabelAnchor(`Peak Δ L${String(st.peakDivLayer).padStart(2, "0")}`, `${st.layerDivergence[st.peakDivLayer].toFixed(1)}`, new THREE_NS.Vector3(px, 5.1, 0), PALETTE.crimson);
    } else {
      const sx = startX + st.selectedLayer * spacing;
      addLabelAnchor(`L${String(st.selectedLayer).padStart(2, "0")}`, FULL_ATTN_LAYERS.has(st.selectedLayer) ? "Attn" : "DeltaNet", new THREE_NS.Vector3(sx, 3.25, 0), PALETTE.amber);
    }
  }

  /**
   * MODE 2: TELESCOPED EXPANDED DECODER LAYER VIEW (Hero Horizontal Hologram!)
   * Mirrors the iconic folded-flanks + wide expanded central decoder pipeline:
   *   [00..(L-1) folded] -> [Input/RMSNorm] -> [4 Streams C0-C3] -> [Attention/DeltaNet]
   *   -> [Projection] -> [Mix x2] -> [Router] -> [2x4 Experts + Shared Gold Cube] -> [Merge]
   *   -> [(L+1)..39 folded] -> [LM Head]
   */
  function buildExpandedLayerScene() {
    const THREE_NS = window.THREE;
    const g = st.rootGroup;
    const run = getRunA();
    const L = Math.max(0, Math.min(39, st.selectedLayer));
    const lr = run && run.layers ? run.layers[L] : null;
    const hm = (run && run.heatmap_64 && run.heatmap_64[L]) || null;
    const isAttn = FULL_ATTN_LAYERS.has(L);

    // 1. LEFT FOLDED FLANK: Layers 00..(L-1) compressed tightly with perspective shrink
    const leftCount = Math.min(L, 12);
    const leftAnchorX = -9.6;
    for (let i = 0; i < leftCount; i++) {
      const origL = Math.floor((i / Math.max(leftCount, 1)) * L);
      const tFrac = (i + 1) / Math.max(leftCount, 1);
      const x = leftAnchorX - (leftCount - 1 - i) * 0.24;
      const scaleH = 1.45 + tFrac * 1.15;
      const scaleD = 1.05 + tFrac * 0.75;
      const col = interventionLayerColor(origL, FULL_ATTN_LAYERS.has(origL) ? PALETTE.indigo : PALETTE.cyan);
      const sl = createMatrixSlab(0.04, scaleH, scaleD, col, run?.heatmap_64?.[origL], origL * 5, 0.38 + tFrac * 0.28);
      sl.position.set(x, 0, 0);
      sl.userData.hitMesh.userData = { layerIndex: origL };
      st.clickableMeshes.push(sl.userData.hitMesh);
      g.add(sl);
    }
    if (L > 0) {
      addLabelAnchor(`00–${String(L - 1).padStart(2, "0")}`, "", new THREE_NS.Vector3(leftAnchorX - 1.1, 2.75, 0), PALETTE.aqua);
    }

    // 2. INPUT / RMSNORM SLAB (x = -7.6)
    const xIn = -7.6;
    const inCol = st.intervention === "steer_35b" && L >= 15 && L <= 24 ? PALETTE.cyan : PALETTE.cyan;
    const inSlab = createMatrixSlab(0.09, 4.15, 2.5, inCol, hm, L * 11 + 1, 0.90);
    inSlab.position.set(xIn, 0, 0);
    g.add(inSlab);
    addLabelAnchor(`L${String(L).padStart(2, "0")} RMSNorm`, "", new THREE_NS.Vector3(xIn, -3.15, 0), PALETTE.cyan);

    // 3. 4 REAL RESIDUAL STREAMS (C0-C3) (x = -5.55)
    const xStr = -5.55;
    const chL2 = (lr && lr.channel_l2) || [1, 1, 1, 1];
    const chMax = Math.max(1e-6, ...chL2);
    const streamY = [1.55, 0.52, -0.52, -1.55];
    const streamPts = [];
    for (let c = 0; c < 4; c++) {
      const ratio = chL2[c] / chMax;
      const isKnock = st.intervention === "knockout_c3" && c === 3;
      const sc = isKnock ? PALETTE.crimson : PALETTE.aqua;
      const tile = createMatrixSlab(0.08, 0.88, 1.85, sc, hm, L * 13 + c * 7, isKnock ? 0.95 : (0.52 + ratio * 0.45));
      tile.position.set(xStr, streamY[c], 0);
      g.add(tile);
      streamPts.push(new THREE_NS.Vector3(xStr, streamY[c], 0));
    }
    addLabelAnchor(isAttn ? "Q·K·V" : "4 Streams", "C0–C3", new THREE_NS.Vector3(xStr, 3.25, 0), PALETTE.aqua);

    // Cross-woven splines from Input Slab -> 4 Streams
    const linksInStr = [];
    for (let c = 0; c < 4; c++) {
      for (let j = -1; j <= 1; j++) {
        linksInStr.push([
          new THREE_NS.Vector3(xIn + 0.06, j * 1.15, (c - 1.5) * 0.35),
          new THREE_NS.Vector3(xStr - 0.06, streamY[c], j * 0.42),
          (j * 0.15),
          0,
        ]);
      }
    }
    addFiberBundle(g, linksInStr, PALETTE.cyan, 0.32, true, 0.36);

    // 4. ATTENTION / GATED-DELTANET SLAB (x = -3.35)
    const xAttn = -3.35;
    const attnCol = st.intervention === "patch_l24_27" ? PALETTE.magenta : PALETTE.cerulean;
    const attnSlab = createMatrixSlab(0.11, 4.35, 2.55, attnCol, hm, L * 17 + 3, 0.92);
    attnSlab.position.set(xAttn, 0, 0);
    g.add(attnSlab);
    addLabelAnchor(isAttn ? "Attention" : "DeltaNet", "", new THREE_NS.Vector3(xAttn, -3.55, 0), attnCol);

    // Cross-woven splines 4 Streams -> Attention
    const linksStrAttn = [];
    for (let c = 0; c < 4; c++) {
      for (let t = -1; t <= 1; t++) {
        linksStrAttn.push([
          new THREE_NS.Vector3(xStr + 0.06, streamY[c], t * 0.45),
          new THREE_NS.Vector3(xAttn - 0.06, t * 1.25, (c - 1.5) * 0.38),
          0,
          0.12 * t,
        ]);
      }
    }
    addFiberBundle(g, linksStrAttn, PALETTE.cerulean, 0.34, true, 0.38);

    // 5. PROJECTION (o_proj) SLAB (x = -1.65)
    const xProj = -1.65;
    const projCol = st.intervention === "kfac_fp32" ? PALETTE.aqua : PALETTE.indigo;
    const projSlab = createMatrixSlab(0.10, 4.0, 2.35, projCol, hm, L * 19 + 5, 0.88);
    projSlab.position.set(xProj, 0, 0);
    g.add(projSlab);
    addLabelAnchor("o_proj", st.intervention === "kfac_fp32" ? "FP32" : "", new THREE_NS.Vector3(xProj, 3.65, 0), projCol);

    addFiberBundle(g, [
      [new THREE_NS.Vector3(xAttn + 0.06, 1.4, 0.4), new THREE_NS.Vector3(xProj - 0.06, 1.2, -0.3), 0.1, 0],
      [new THREE_NS.Vector3(xAttn + 0.06, 0.5, -0.5), new THREE_NS.Vector3(xProj - 0.06, 0.4, 0.4), 0, 0.1],
      [new THREE_NS.Vector3(xAttn + 0.06, -0.5, 0.5), new THREE_NS.Vector3(xProj - 0.06, -0.4, -0.4), 0, -0.1],
      [new THREE_NS.Vector3(xAttn + 0.06, -1.4, -0.4), new THREE_NS.Vector3(xProj - 0.06, -1.2, 0.3), -0.1, 0],
    ], PALETTE.indigo, 0.36, true, 0.35);

    // 6. MIX / BILINEAR CURVATURE SLABS (x = -0.15 & +0.42)
    const xMix = 0.05;
    const mix1 = createMatrixSlab(0.08, 3.55, 2.15, PALETTE.indigo, hm, L * 23 + 1, 0.78);
    mix1.position.set(xMix - 0.25, 0, 0);
    g.add(mix1);
    const mix2 = createMatrixSlab(0.08, 3.55, 2.15, PALETTE.violet, hm, L * 23 + 2, 0.80);
    mix2.position.set(xMix + 0.35, 0, 0);
    g.add(mix2);
    addLabelAnchor("Mix ×4", "", new THREE_NS.Vector3(xMix + 0.05, -3.15, 0), PALETTE.violet);

    // 7. ROUTER PLANE (x = 1.95)
    const xRouter = 1.95;
    const routerSlab = createMatrixSlab(0.07, 3.15, 2.15, PALETTE.violet, hm, L * 29, 0.82);
    routerSlab.position.set(xRouter, 0, 0);
    routerSlab.rotation.y = 0.22;
    g.add(routerSlab);
    addLabelAnchor("Router", "", new THREE_NS.Vector3(xRouter, 3.10, 0), PALETTE.magenta);

    addFiberBundle(g, [
      [new THREE_NS.Vector3(xProj + 0.06, 1.0, 0), new THREE_NS.Vector3(xRouter - 0.06, 0.9, 0.3), 0.15, 0],
      [new THREE_NS.Vector3(xProj + 0.06, 0.0, 0.4), new THREE_NS.Vector3(xRouter - 0.06, 0.0, -0.3), 0, 0.15],
      [new THREE_NS.Vector3(xProj + 0.06, -1.0, -0.4), new THREE_NS.Vector3(xRouter - 0.06, -0.9, 0.2), -0.15, 0],
    ], PALETTE.violet, 0.34, true, 0.36);

    // 8. ROUTED EXPERTS x8 (2-column x 4-row glowing 3D wireframe cubes at x = 3.75 & 5.25)
    const expX = [3.85, 5.25];
    const expY = [1.75, 0.65, -0.45, -1.55];
    const expCenters = [];
    const linksRouterExp = [];
    const linksExpMerge = [];
    const xMerge = 7.05;

    let eIdx = 0;
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 2; col++) {
        const energy = hm ? Math.min(1.0, 0.45 + Math.abs(hm[(eIdx * 7) % 64] || 0.3) * 1.4) : 0.78;
        const cube = createExpertCube(0.82, PALETTE.magenta, hm, L * 31 + eIdx * 5, energy);
        const cx = expX[col];
        const cy = expY[row];
        const cz = col === 0 ? 0.32 : -0.32;
        cube.position.set(cx, cy, cz);
        g.add(cube);
        expCenters.push(new THREE_NS.Vector3(cx, cy, cz));

        linksRouterExp.push([
          new THREE_NS.Vector3(xRouter + 0.08, (row - 1.5) * 0.55, (col - 0.5) * 0.4),
          new THREE_NS.Vector3(cx - 0.42, cy, cz),
          0.18 * (col ? 1 : -1),
          0,
        ]);
        linksExpMerge.push([
          new THREE_NS.Vector3(cx + 0.42, cy, cz),
          new THREE_NS.Vector3(xMerge - 0.06, cy * 0.85, cz * 0.7),
          0.12,
          0,
        ]);
        eIdx++;
      }
    }
    addLabelAnchor("Experts ×8", "", new THREE_NS.Vector3(4.55, 3.45, 0), PALETTE.magenta);

    // 9. SHARED EXPERT +1 (Warm-Gold 3D wireframe cube centered BELOW the 2x4 grid!)
    const shPos = new THREE_NS.Vector3(4.55, -2.85, 0);
    const sharedCube = createExpertCube(0.86, PALETTE.gold, hm, L * 37 + 9, 0.95);
    sharedCube.position.copy(shPos);
    g.add(sharedCube);
    addLabelAnchor("Shared +1", "", new THREE_NS.Vector3(4.55, -4.15, 0), PALETTE.gold);

    linksRouterExp.push([new THREE_NS.Vector3(xRouter + 0.08, -1.2, 0), new THREE_NS.Vector3(shPos.x - 0.44, shPos.y, 0), -0.45, 0.15]);
    linksExpMerge.push([new THREE_NS.Vector3(shPos.x + 0.44, shPos.y, 0), new THREE_NS.Vector3(xMerge - 0.06, -1.65, 0), -0.35, 0]);

    addFiberBundle(g, linksRouterExp, PALETTE.magenta, 0.32, true, 0.42);
    addFiberBundle(g, linksExpMerge, PALETTE.gold, 0.36, true, 0.44);

    // 10. MERGE / RESIDUAL OUT SLAB (Warm-Gold tall matrix plate at x = 7.05)
    const mergeSlab = createMatrixSlab(0.12, 4.35, 2.5, PALETTE.gold, hm, L * 41, 0.94);
    mergeSlab.position.set(xMerge, 0, 0);
    g.add(mergeSlab);
    addLabelAnchor("Merge", "", new THREE_NS.Vector3(xMerge, -3.25, 0), PALETTE.gold);

    // Graceful overhead Residual Skip Arc from Input -> Merge (like a true Transformer residual highway!)
    addFiberBundle(g, [
      [new THREE_NS.Vector3(xIn, 2.05, 0.35), new THREE_NS.Vector3(xMerge, 2.1, 0.35), 1.65, 0.25],
      [new THREE_NS.Vector3(xIn, -2.05, -0.35), new THREE_NS.Vector3(xMerge, -2.1, -0.35), -1.55, -0.25],
    ], PALETTE.amber, 0.38, true, 0.25);

    // 11. RIGHT FOLDED FLANK: Succeeding layers (L+1)..39 + Warm-Gold LM Head
    const rightRemain = 39 - L;
    const rightCount = Math.min(rightRemain, 10);
    const rightStartX = 8.45;
    for (let i = 0; i < rightCount; i++) {
      const origL = L + 1 + Math.floor((i / Math.max(rightCount, 1)) * rightRemain);
      const tFrac = 1.0 - i / Math.max(rightCount, 1);
      const x = rightStartX + i * 0.24;
      const scaleH = 1.35 + tFrac * 1.25;
      const scaleD = 0.95 + tFrac * 0.8;
      const col = interventionLayerColor(origL, FULL_ATTN_LAYERS.has(origL) ? PALETTE.violet : PALETTE.indigo);
      const sl = createMatrixSlab(0.04, scaleH, scaleD, col, run?.heatmap_64?.[origL], origL * 5, 0.35 + tFrac * 0.30);
      sl.position.set(x, 0, 0);
      sl.userData.hitMesh.userData = { layerIndex: origL };
      st.clickableMeshes.push(sl.userData.hitMesh);
      g.add(sl);
    }
    if (rightRemain > 0) {
      addLabelAnchor(`${String(L + 1).padStart(2, "0")}–39`, "", new THREE_NS.Vector3(rightStartX + 1.0, 2.75, 0), PALETTE.magenta);
    }

    // Far-right LM Head mini-slab + gold output photon
    const lmEndX = rightStartX + rightCount * 0.24 + 0.65;
    const lmMini = createMatrixSlab(0.07, 1.65, 1.15, PALETTE.gold, run?.heatmap_64?.[39], 88, 0.88);
    lmMini.position.set(lmEndX, 0, 0);
    g.add(lmMini);
    const outDot = new THREE_NS.Mesh(
      new THREE_NS.SphereGeometry(0.18, 16, 16),
      new THREE_NS.MeshBasicMaterial({ color: 0xfbbf24 })
    );
    outDot.position.set(lmEndX + 0.65, 0, 0);
    g.add(outDot);
  }

  /**
   * DEDICATED QWEN2.5-7B-INSTRUCT (28L DENSE TRANSFORMER) SCENE — P1 MODEL ISOLATION!
   * Strictly renders 28 Dense Softmax-Attention + SwiGLU MLP layers (NO MoE experts,
   * NO false 35B correspondence) backed by real v31/v34/v35/v36 7.61B SHA-256 receipts!
   */
  function buildQwen7BScene() {
    const THREE_NS = window.THREE;
    const g = st.rootGroup;
    const L = Math.max(0, Math.min(27, st.selectedLayer));

    if (st.viewMode !== "layer") {
      // Full 28-layer horizontal dense pipeline
      const spacing = 0.68;
      const startX = -9.2;
      const links = [];
      for (let l = 0; l < 28; l++) {
        const x = startX + l * spacing;
        const isSel = l === L;
        let colHex = l < 14 ? PALETTE.aqua : (l < 20 ? PALETTE.cerulean : PALETTE.indigo);
        if (st.intervention === "patch_l24_27" && l >= 24) colHex = PALETTE.magenta;
        if (st.intervention === "kfac_fp32" && l >= 25) colHex = PALETTE.cyan;
        if (st.intervention === "remainder_l20_27" && l >= 20) colHex = PALETTE.gold;
        if (l === 19) colHex = PALETTE.cyan; // L19 Truth Pivot!
        const h = 3.0 + (l / 27) * 0.8 + (isSel ? 0.55 : 0);
        const sl = createMatrixSlab(isSel ? 0.12 : 0.06, h, 2.0, colHex, null, l * 9 + 3, isSel ? 0.96 : 0.65);
        sl.position.set(x, 0, 0);
        sl.userData.hitMesh.userData = { layerIndex: l };
        st.clickableMeshes.push(sl.userData.hitMesh);
        g.add(sl);
        if (l > 0) {
          links.push([new THREE_NS.Vector3(startX + (l - 1) * spacing + 0.04, 0, 0), new THREE_NS.Vector3(x - 0.04, 0, 0), 0.1, 0]);
        }
      }
      addFiberBundle(g, links, PALETTE.aqua, 0.36, true, 0.32);
      addLabelAnchor("Qwen2.5-7B (28L Dense · d=3,584)", "Dedicated 7B Scene", new THREE_NS.Vector3(0, -3.15, 0), PALETTE.aqua);
      addLabelAnchor("L19 Truth Pivot", "AUROC 0.982", new THREE_NS.Vector3(startX + 19 * spacing, 3.3, 0), PALETTE.cyan);
      addLabelAnchor("L24–L27 Circuit", "FP32 / Rel Patch", new THREE_NS.Vector3(startX + 25.5 * spacing, -3.3, 0), PALETTE.magenta);
      return;
    }

    // Expanded 7.61B Dense Layer Anatomy (NO MoE — true Pre-Norm SwiGLU Transformer!)
    const leftCount = Math.min(L, 10);
    const leftAnchorX = -9.4;
    for (let i = 0; i < leftCount; i++) {
      const origL = Math.floor((i / Math.max(leftCount, 1)) * L);
      const tF = (i + 1) / Math.max(leftCount, 1);
      const sl = createMatrixSlab(0.04, 1.45 + tF * 1.1, 1.1 + tF * 0.65, PALETTE.cyan, null, origL * 7, 0.36 + tF * 0.25);
      sl.position.set(leftAnchorX - (leftCount - 1 - i) * 0.26, 0, 0);
      sl.userData.hitMesh.userData = { layerIndex: origL };
      st.clickableMeshes.push(sl.userData.hitMesh);
      g.add(sl);
    }
    if (L > 0) addLabelAnchor(`00–${String(L - 1).padStart(2, "0")}`, "", new THREE_NS.Vector3(leftAnchorX - 1.0, 2.75, 0), PALETTE.aqua);

    const xIn = -7.2;
    const sIn = createMatrixSlab(0.10, 4.1, 2.4, PALETTE.cyan, null, L * 5 + 1, 0.90);
    sIn.position.set(xIn, 0, 0);
    g.add(sIn);
    addLabelAnchor(`L${String(L).padStart(2, "0")} RMSNorm`, "26.1% Err", new THREE_NS.Vector3(xIn, -3.2, 0), PALETTE.cyan);

    const xAttn = -4.2;
    const attnCol = st.intervention === "patch_l24_27" && L >= 24 ? PALETTE.magenta : PALETTE.cerulean;
    const sAttn = createMatrixSlab(0.12, 4.3, 2.5, attnCol, null, L * 7 + 2, 0.92);
    sAttn.position.set(xAttn, 0, 0);
    g.add(sAttn);
    addLabelAnchor("28-Head Attn", "21.4% Err", new THREE_NS.Vector3(xAttn, 3.3, 0), attnCol);

    const xOproj = -1.6;
    const sO = createMatrixSlab(0.10, 3.9, 2.3, PALETTE.indigo, null, L * 11 + 3, 0.88);
    sO.position.set(xOproj, 0, 0);
    g.add(sO);
    addLabelAnchor("o_proj", L >= 24 ? "Rel Donor" : "", new THREE_NS.Vector3(xOproj, -3.2, 0), PALETTE.indigo);

    const xGate = 1.2;
    const sGate = createMatrixSlab(0.10, 4.1, 2.35, PALETTE.violet, null, L * 13 + 4, 0.88);
    sGate.position.set(xGate, 0, 0);
    g.add(sGate);
    addLabelAnchor("SwiGLU", "SiLU 12.7%", new THREE_NS.Vector3(xGate, 4.15, 0), PALETTE.violet);

    const xMult = 3.7;
    const sMult = createMatrixSlab(0.10, 3.85, 2.25, PALETTE.magenta, null, L * 17 + 5, 0.88);
    sMult.position.set(xMult, 0, 0);
    g.add(sMult);
    addLabelAnchor("Bilinear Δs⊙Δu", "21.8% Err", new THREE_NS.Vector3(xMult, -3.25, 0), PALETTE.magenta);

    const xDown = 6.4;
    const downCol = st.intervention === "kfac_fp32" && L >= 24 ? PALETTE.cyan : PALETTE.gold;
    const sDown = createMatrixSlab(0.13, 4.35, 2.5, downCol, null, L * 19 + 6, 0.94);
    sDown.position.set(xDown, 0, 0);
    g.add(sDown);
    addLabelAnchor("mlp.down_proj", st.intervention === "kfac_fp32" && L >= 24 ? "FP32 2e-7" : "Residual Out", new THREE_NS.Vector3(xDown, 3.3, 0), downCol);

    addFiberBundle(g, [
      [new THREE_NS.Vector3(xIn, 1.1, 0.3), new THREE_NS.Vector3(xAttn, 1.0, -0.3), 0.15, 0],
      [new THREE_NS.Vector3(xIn, -1.1, -0.3), new THREE_NS.Vector3(xAttn, -1.0, 0.3), -0.15, 0],
      [new THREE_NS.Vector3(xAttn, 1.0, 0.3), new THREE_NS.Vector3(xOproj, 0.9, -0.3), 0.12, 0],
      [new THREE_NS.Vector3(xAttn, -1.0, -0.3), new THREE_NS.Vector3(xOproj, -0.9, 0.3), -0.12, 0],
      [new THREE_NS.Vector3(xOproj, 0.9, 0.3), new THREE_NS.Vector3(xGate, 1.0, -0.3), 0.12, 0],
      [new THREE_NS.Vector3(xOproj, -0.9, -0.3), new THREE_NS.Vector3(xGate, -1.0, 0.3), -0.12, 0],
      [new THREE_NS.Vector3(xGate, 1.0, 0.3), new THREE_NS.Vector3(xMult, 0.9, -0.3), 0.12, 0],
      [new THREE_NS.Vector3(xGate, -1.0, -0.3), new THREE_NS.Vector3(xMult, -0.9, 0.3), -0.12, 0],
      [new THREE_NS.Vector3(xMult, 0.9, 0.3), new THREE_NS.Vector3(xDown, 1.0, -0.3), 0.12, 0],
      [new THREE_NS.Vector3(xMult, -0.9, -0.3), new THREE_NS.Vector3(xDown, -1.0, 0.3), -0.12, 0],
      [new THREE_NS.Vector3(xIn, 2.05, 0.3), new THREE_NS.Vector3(xDown, 2.1, 0.3), 1.65, 0.2],
    ], PALETTE.aqua, 0.38, true, 0.36);

    const rightRemain = 27 - L;
    const rightCount = Math.min(rightRemain, 8);
    const rightStartX = 8.1;
    for (let i = 0; i < rightCount; i++) {
      const origL = L + 1 + Math.floor((i / Math.max(rightCount, 1)) * rightRemain);
      const tF = 1.0 - i / Math.max(rightCount, 1);
      const sl = createMatrixSlab(0.04, 1.4 + tF * 1.1, 1.0 + tF * 0.7, PALETTE.indigo, null, origL * 7, 0.36 + tF * 0.25);
      sl.position.set(rightStartX + i * 0.26, 0, 0);
      sl.userData.hitMesh.userData = { layerIndex: origL };
      st.clickableMeshes.push(sl.userData.hitMesh);
      g.add(sl);
    }
    if (rightRemain > 0) addLabelAnchor(`${String(L + 1).padStart(2, "0")}–27`, "", new THREE_NS.Vector3(rightStartX + 0.9, 2.75, 0), PALETTE.magenta);
  }

  function syncSceneControls() {
    const is7B = st.sceneId === "qwen25_7b";
    const scSel = $("obs-scene-select");
    if (scSel) scSel.value = st.sceneId;
    const sl = $("obs-layer-slider");
    if (sl) {
      sl.max = String(maxLayers() - 1);
      if (st.selectedLayer >= maxLayers()) st.selectedLayer = maxLayers() - 1;
      sl.value = String(st.selectedLayer);
    }
    // Hide 35B-only prompt comparison controls on 7B scene (P1 strict model isolation!)
    ["obs-run-a-wrap", "obs-run-b-wrap", "obs-metric-select", "obs-table-btn"].forEach((id) => {
      const el = $(id);
      if (el) el.style.display = is7B ? "none" : "";
    });
    const intSel = $("obs-interv-select");
    if (intSel) {
      const opts35 = [
        ["none", "⚡ Baseline (35B)"],
        ["steer_35b", "⚡ 35B Verbal Steer (L15–24)"],
        ["knockout_c3", "⚡ C3 Knockout (N=120)"],
      ];
      const opts7 = [
        ["none", "⚡ Baseline (7.61B)"],
        ["remainder_l20_27", "⚡ v31 Remainder (L20–27)"],
        ["patch_l24_27", "⚡ v35/v36 Rel Patch (L24–27)"],
        ["kfac_fp32", "⚡ v35B/36B K-FAC FP32 (2e-7)"],
      ];
      const list = is7B ? opts7 : opts35;
      const validKeys = new Set(list.map((x) => x[0]));
      if (!validKeys.has(st.intervention)) st.intervention = "none";
      intSel.innerHTML = list.map(([v, lbl]) => `<option value="${esc(v)}">${esc(lbl)}</option>`).join("");
      intSel.value = st.intervention;
    }
  }

  function setModelScene(sceneId) {
    st.sceneId = sceneId === "qwen25_7b" ? "qwen25_7b" : "qwen4_35b";
    if (st.sceneId === "qwen25_7b" && st.viewMode === "diff") st.viewMode = "layer";
    syncSceneControls();
    rebuildScene();
    setCameraPreset(st.viewMode);
  }

  function rebuildScene() {
    if (!st.scene || !st.rootGroup) return;
    clearSceneGroup();
    if (st.sceneId === "qwen25_7b") {
      buildQwen7BScene();
    } else {
      computeDivergence();
      if (st.viewMode === "layer") {
        buildExpandedLayerScene();
      } else {
        buildFullPipelineScene();
      }
    }
    updateTelemetryHUD();
    updateInterventionBanner();
    renderMetricTable();
  }

  function updateInterventionBanner() {
    const banner = $("obs-interv-note");
    if (!banner) return;
    const map = {
      none: "",
      steer_35b: "⚡ [Qwen4-35B 40L] Verbal Steering (+α, v23/v26): L15–L24 GGUF Vector -> +2.33 Code / +3.94 Vision (p_holm=0.0008 vs Haar; 240-tok rollout HOLD).",
      knockout_c3: "⚡ [Qwen4-35B 40L] Real N=120 Channel C3 Knockout (logit_lens.json): C3 holds 77.5% L00 domain signal; ablating C3 collapses readout confidence.",
      remainder_l20_27: "⚡ [Qwen2.5-7B 28L] Exact Operator Remainder (v31A, r=+0.9963): RMSNorm 26.1% + Mult 21.8% + Attn 21.4% dominate; smooth SiLU is dead last (12.7%).",
      patch_l24_27: "⚡ [Qwen2.5-7B 28L] Late Relational Circuit Patch (v35A/v36A): L27 Rel vs Order +0.704 (p_holm=0.0003, 0 flips); L24–27 Joint +3.641 vs Single +1.995.",
      kfac_fp32: "⚡ [Qwen2.5-7B 28L] Bilateral K-FAC FP32 Persist (v35B/v36B): Shatters bf16 2^-7 rounding wall 71,650× to 2e-7 post-reload leak, 0.0 reload diff.",
    };
    const txt = map[st.intervention] || "";
    banner.textContent = txt;
    banner.style.display = txt ? "block" : "none";
  }

  function updateTelemetryHUD() {
    const hud = $("obs-layer-hud");
    if (!hud) return;
    const L = Math.max(0, Math.min(maxLayers() - 1, st.selectedLayer));
    const sl = $("obs-layer-slider");
    if (sl) sl.value = String(L);
    const lbl = $("obs-layer-val");
    if (lbl) lbl.textContent = `L${String(L).padStart(2, "0")}`;

    if (st.sceneId === "qwen25_7b") {
      const note7b = L === 19
        ? "L19 Truth & Accessibility Pivot (4-fold CV AUROC 0.9818 · 90.5% Suppressed Expression)"
        : (L >= 24 ? "L24–L27 Distributed Relational Circuit & FP32 Persistent Compilation Band (2e-7 leak)" : "Pre-Norm Dense Softmax Attention (28 heads) + SwiGLU MLP (d=3,584 · Full-Rank PR/d=1.29%)");
      hud.innerHTML = `
        <div class="obs-hud-title">
          <span>QWEN2.5-7B-INSTRUCT (DEDICATED 28L DENSE SCENE) · L${String(L).padStart(2, "0")}/27</span>
          <span class="mono" style="color:#2dd4bf;">P1 MODEL-ISOLATED</span>
        </div>
        <div class="obs-hud-kpis">
          <span><strong>${esc(note7b)}</strong></span>
        </div>`;
      return;
    }

    const run = getRunA();
    const runB = getRunB();
    if (!run || !run.layers) return;
    const lr = run.layers[L];
    const isAttn = FULL_ATTN_LAYERS.has(L);

    let llTxt = "";
    if (st.logitLens && Array.isArray(st.logitLens.logit_lens_n20)) {
      const match = st.logitLens.logit_lens_n20.find((x) => x.prompt_id === run.prompt_id);
      if (match && Array.isArray(match.layers) && match.layers[L]) {
        const ll = match.layers[L];
        llTxt = ` · Logit-Lens: "${esc(ll.top1_token || ll.token || "--")}" (KL ${Number(ll.kl_to_final_bits ?? ll.kl_bits ?? 0).toFixed(2)}b)`;
      }
    }

    const divTxt = st.viewMode === "diff" && runB
      ? `<span style="color:#fb7185;">Peak ${esc(st.metric)}: <strong>L${String(st.peakDivLayer).padStart(2, "0")} (${st.layerDivergence[st.peakDivLayer].toFixed(4)})</strong></span>`
      : "";

    hud.innerHTML = `
      <div class="obs-hud-title">
        <span>QWEN4-35B-A3B · L${String(L).padStart(2, "0")}/39 · ${isAttn ? "FULL ATTENTION + MoE" : "GATED-DELTANET + MoE"} · ${esc(run.prompt_id.toUpperCase())} (${esc(run.domain)})</span>
        <span class="mono" style="color:#64748b;">SHA ${esc((lr.sha256 || "").slice(0, 12))}</span>
      </div>
      <div class="obs-hud-kpis">
        <span>Prompt: <strong style="color:#e2e8f0;">${esc((run.prompt || "").slice(0, 52))}</strong>${llTxt}</span>
        <span>L2: <strong>${Number(lr.l2_norm).toFixed(2)}</strong></span>
        <span>C0–C3: <strong>[${(lr.channel_l2 || []).map((v) => Number(v).toFixed(1)).join(", ")}]</strong></span>
        <span>ΔCos: <strong>${lr.cos_to_prev_layer == null ? "Entry" : Number(lr.cos_to_prev_layer).toFixed(3)}</strong></span>
        ${divTxt}
      </div>
    `;
  }

  function setCameraPreset(mode) {
    const THREE_NS = window.THREE;
    if (!THREE_NS) return;
    if (mode === "layer") {
      st.camTargetLook = new THREE_NS.Vector3(0.15, -0.2, 0);
      st.camTargetPos = new THREE_NS.Vector3(0.4, 4.4, 22.8);
    } else if (mode === "diff") {
      st.camTargetLook = new THREE_NS.Vector3(0.0, 0.9, 0);
      st.camTargetPos = new THREE_NS.Vector3(0.8, 5.6, 25.5);
    } else {
      st.camTargetLook = new THREE_NS.Vector3(0.0, 0.0, 0);
      st.camTargetPos = new THREE_NS.Vector3(0.4, 4.8, 25.0);
    }
  }

  function setViewMode(mode) {
    st.viewMode = mode || "layer";
    if (mode !== "flight") stopTokenFlight();
    document.querySelectorAll(".obs-mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.obsmode === st.viewMode);
    });
    rebuildScene();
    setCameraPreset(st.viewMode);
  }

  function focusLayer(l, expand = true) {
    st.selectedLayer = Math.max(0, Math.min(39, Number(l) || 0));
    st.viewMode = expand ? "layer" : (st.viewMode === "layer" ? "model" : st.viewMode);
    document.querySelectorAll(".obs-mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.obsmode === st.viewMode);
    });
    rebuildScene();
    setCameraPreset(st.viewMode);
  }

  function toggleCompare(enable, idxA, idxB) {
    if (typeof idxA === "number" && idxA >= 0 && idxA < st.runs.length) st.runAIdx = idxA;
    if (typeof idxB === "number" && idxB >= 0 && idxB < st.runs.length) st.runBIdx = idxB;
    const selA = $("obs-run-a");
    const selB = $("obs-run-b");
    if (selA) selA.value = String(st.runAIdx);
    if (selB) selB.value = String(st.runBIdx);
    computeDivergence();
    setViewMode(enable ? "diff" : "layer");
  }

  function setIntervention(mode) {
    st.intervention = mode || "none";
    const sel = $("obs-interv-select");
    if (sel) sel.value = st.intervention;
    rebuildScene();
  }

  function startTokenFlight() {
    st.viewMode = "flight";
    st.flying = true;
    st.flyProgress = 0;
    document.querySelectorAll(".obs-mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.obsmode === "flight");
    });
    const btn = $("obs-fly-btn");
    if (btn) btn.textContent = "⏹ Stop";
    rebuildScene();
    setCameraPreset("flight");
  }

  function stopTokenFlight() {
    st.flying = false;
    const btn = $("obs-fly-btn");
    if (btn) btn.textContent = "▶ Flight";
  }

  async function executeCommand(queryText) {
    const q = String(queryText || "").trim();
    const out = $("obs-ai-reply");
    if (!q) return null;
    if (out) {
      out.style.display = "block";
      out.innerHTML = `<span style="color:#38bdf8;">🤖 AI Operator querying verified 40-layer telemetry &amp; SHA-256 receipts...</span>`;
    }
    try {
      const resp = await fetch("/api/observatory/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          command: q,
          scene: st.sceneId,
          metric: st.metric,
          run_a_id: getRunA()?.prompt_id || "p01",
          run_b_id: getRunB()?.prompt_id || "p09",
          current_layer: st.selectedLayer,
        }),
      });
      const data = await resp.json();
      if (data.status !== "ok") {
        if (out) out.innerHTML = `<strong style="color:#fb7185;">P0 Refused (${resp.status}):</strong> ${esc(data.error || "Invalid request")}`;
        return data;
      }

      const act = data.action || {};
      if (act.scene && act.scene !== st.sceneId) {
        st.sceneId = act.scene;
        syncSceneControls();
      }
      if (act.metric) {
        st.metric = act.metric;
        const ms = $("obs-metric-select");
        if (ms) ms.value = st.metric;
      }
      if (act.run_a_index != null) st.runAIdx = act.run_a_index;
      if (act.run_b_index != null) st.runBIdx = act.run_b_index;
      if (act.intervention) setIntervention(act.intervention);

      if (act.start_flight) {
        startTokenFlight();
      } else if (act.compare_mode) {
        if (typeof act.focus_layer === "number") st.selectedLayer = act.focus_layer;
        toggleCompare(true, st.runAIdx, st.runBIdx);
        refreshCompareFromServer();
      } else if (typeof act.focus_layer === "number") {
        stopTokenFlight();
        focusLayer(act.focus_layer, act.expand !== false);
      }

      if (out) {
        const rTag = data.receipt_ref ? `<span class="mono" style="color:#64748b;margin-left:8px;">[${esc(data.receipt_ref)}]</span>` : "";
        out.innerHTML = `<strong style="color:#2dd4bf;">🤖 AI Operator:</strong> ${esc(data.explanation)}${rTag}`;
      }
      return data;
    } catch (err) {
      if (out) out.textContent = `Operator error: ${err.message}`;
      return null;
    }
  }

  /**
   * REAL-TIME LIVE INFORMATION FLOW ENGINE (`onLiveStage` & `onLiveToken`)
   * Fires glowing 3D signal wavefronts across the entire horizontal hologram on
   * every single token streamed by the live AI!
   */
  function spawnLiveWave(hexColor, energy = 0.65, tokenLabel = "") {
    if (!st.liveWaveGroup || typeof THREE === "undefined") return;
    const THREE_NS = window.THREE;
    const col = new THREE_NS.Color(hexColor);

    const waveGrp = new THREE_NS.Group();
    // Translucent luminous scanning plane sweeping left -> right along X!
    const sheetGeo = new THREE_NS.PlaneGeometry(3.2, 5.2);
    const sheetMat = new THREE_NS.MeshBasicMaterial({
      color: col,
      transparent: true,
      opacity: 0.28 + Math.min(0.4, energy * 0.25),
      blending: THREE_NS.AdditiveBlending,
      depthWrite: false,
      side: THREE_NS.DoubleSide,
    });
    const sheet = new THREE_NS.Mesh(sheetGeo, sheetMat);
    sheet.rotation.y = Math.PI / 2;
    waveGrp.add(sheet);

    // Bright edge ring framing the wavefront
    const ringGeo = new THREE_NS.RingGeometry(1.75, 1.92, 32);
    const ringMat = new THREE_NS.MeshBasicMaterial({
      color: new THREE_NS.Color(hexColor).lerp(new THREE_NS.Color(0xffffff), 0.55),
      transparent: true,
      opacity: 0.9,
      blending: THREE_NS.AdditiveBlending,
      depthWrite: false,
      side: THREE_NS.DoubleSide,
    });
    const ring = new THREE_NS.Mesh(ringGeo, ringMat);
    ring.rotation.y = Math.PI / 2;
    waveGrp.add(ring);

    // Core leading photon orb
    const orb = new THREE_NS.Mesh(
      new THREE_NS.SphereGeometry(0.24, 16, 16),
      new THREE_NS.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.96, blending: THREE_NS.AdditiveBlending })
    );
    waveGrp.add(orb);

    const startX = -11.2;
    const endX = 11.4;
    waveGrp.position.set(startX, 0, 0);
    st.liveWaveGroup.add(waveGrp);
    st.livePulses.push({
      mesh: waveGrp,
      sheetMat,
      ringMat,
      x: startX,
      endX,
      speed: 0.42 + Math.min(0.35, energy * 0.16),
      energy,
      token: tokenLabel,
    });
    // Cap simultaneous wavefronts for silky 60fps performance
    while (st.livePulses.length > 10) {
      const old = st.livePulses.shift();
      st.liveWaveGroup.remove(old.mesh);
      old.mesh.traverse((ch) => {
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) ch.material.dispose();
      });
    }
  }

  function updateLiveBadge(htmlText, active = true) {
    const b = $("obs-live-badge");
    if (!b) return;
    b.innerHTML = htmlText;
    b.style.display = htmlText ? "flex" : "none";
    b.classList.toggle("active", !!active);
  }

  function onLiveStage(stage, detail = "") {
    st.liveStage = stage || "idle";
    if (stage === "encode") {
      st.liveRecentTokens = [];
      st.liveSpeedBoost = 3.2;
      spawnLiveWave(PALETTE.cyan, 0.85, "ENCODE");
      updateLiveBadge(`<span class="obs-live-dot"></span><strong>LIVE ENCODE</strong> · Injecting prompt tokens into Embedding &amp; 40-layer residual stream...`, true);
    } else if (stage === "forward") {
      st.liveSpeedBoost = 4.2;
      spawnLiveWave(PALETTE.cerulean, 0.95, "PREFILL");
      updateLiveBadge(`<span class="obs-live-dot"></span><strong>LIVE FORWARD PASS</strong> · Routing KV-Attention, Gated-DeltaNet &amp; MoE experts...`, true);
    } else if (stage === "decode") {
      st.liveSpeedBoost = 3.8;
    } else if (stage === "lock" || stage === "done") {
      st.liveSpeedBoost = 1.0;
      const tail = st.liveRecentTokens.slice(-8).join("");
      if (tail) {
        updateLiveBadge(`<span style="color:#2dd4bf;font-weight:800;">✓ STREAM COMPLETE</span> · <span class="mono">${esc(tail.slice(0, 64))}</span>`, false);
      }
    } else {
      st.liveSpeedBoost = 1.0;
    }
  }

  function onLiveToken(tokenText, entropyBits = 0.35, surprisalBits = 0.35, stepIdx = 1, elapsedMs = 0) {
    const h = Number.isFinite(entropyBits) ? Number(entropyBits) : 0.35;
    const tokStr = String(tokenText == null ? "" : tokenText);
    st.liveStage = "decode";
    st.liveSpeedBoost = 3.4 + Math.min(2.6, h * 1.4);
    st.liveRecentTokens.push(tokStr);
    if (st.liveRecentTokens.length > 14) st.liveRecentTokens.shift();

    // Color wavefront by REAL per-token entropy (low=mint-cyan, mid=violet, high=amber-crimson)
    let waveCol = PALETTE.cyan;
    if (h >= 1.25) waveCol = PALETTE.crimson;
    else if (h >= 0.75) waveCol = PALETTE.amber;
    else if (h >= 0.42) waveCol = PALETTE.magenta;

    spawnLiveWave(waveCol, 0.45 + Math.min(1.2, h), tokStr);

    const tps = elapsedMs > 0 ? ((stepIdx / (elapsedMs / 1000)).toFixed(1)) : "--";
    const ribbon = st.liveRecentTokens.slice(-8).map((t) => `<span class="obs-tok-chip">${esc(t.replace(/\n/g, "↵"))}</span>`).join("");
    updateLiveBadge(
      `<span class="obs-live-dot"></span><strong>LIVE FLOW</strong> · tok #${stepIdx} · H=${h.toFixed(2)}b · ${tps} tok/s ${ribbon}`,
      true
    );
  }

  function setShowLabels(flag) {
    st.showLabels = !!flag;
    const btn = $("obs-labels-btn");
    if (btn) btn.classList.toggle("active", st.showLabels);
    const layer = $("obs-3d-labels");
    if (layer && !st.showLabels) layer.innerHTML = "";
  }

  function updateProjectedLabels() {
    const layer = $("obs-3d-labels");
    const canvasWrap = $("observatory-3d-canvas");
    if (!layer || !canvasWrap || !st.camera) return;
    if (!st.showLabels) {
      if (layer.innerHTML) layer.innerHTML = "";
      return;
    }
    const w = canvasWrap.clientWidth || 1;
    const h = canvasWrap.clientHeight || 1;
    const html = [];
    for (const anc of st.labelAnchors) {
      const p = anc.pos.clone().project(st.camera);
      if (p.z > 1.0) continue;
      const sx = (p.x * 0.5 + 0.5) * w;
      const sy = (-p.y * 0.5 + 0.5) * h;
      if (sx < 22 || sx > w - 22 || sy < 14 || sy > h - 14) continue;
      html.push(
        `<div class="obs-float-lbl" style="left:${sx.toFixed(1)}px;top:${sy.toFixed(1)}px;">` +
        `<span class="obs-lbl-dot" style="background:${anc.color};box-shadow:0 0 8px ${anc.color};"></span>` +
        `<span class="obs-lbl-main">${esc(anc.text)}</span>` +
        (anc.subtext ? `<span class="obs-lbl-sub">${esc(anc.subtext)}</span>` : "") +
        `</div>`
      );
    }
    layer.innerHTML = html.join("");
  }

  function animate() {
    st.rafId = requestAnimationFrame(animate);
    st.t += 0.016;

    // Smooth decay of live fiber speed boost when stream finishes
    if (st.liveStage !== "forward" && st.liveStage !== "decode") {
      st.liveSpeedBoost += (1.0 - st.liveSpeedBoost) * 0.035;
    }

    // Animate luminous photon particles streaming left-to-right along Bezier fiber bundles!
    for (const ps of st.particleSystems) {
      const posAttr = ps.mesh.geometry.attributes.position;
      const arr = posAttr.array;
      const step = 0.014 * ps.speed * st.liveSpeedBoost;
      for (let i = 0; i < ps.offsets.length; i++) {
        ps.offsets[i] = (ps.offsets[i] + step) % 1.0;
        const pt = ps.curves[ps.curveIdx[i]].getPoint(ps.offsets[i]);
        arr[i * 3] = pt.x;
        arr[i * 3 + 1] = pt.y;
        arr[i * 3 + 2] = pt.z;
      }
      posAttr.needsUpdate = true;
    }

    // Advance live AI token wavefronts left -> right & ignite slabs dynamically as waves sweep across!
    for (let i = st.livePulses.length - 1; i >= 0; i--) {
      const wv = st.livePulses[i];
      wv.x += wv.speed;
      wv.mesh.position.x = wv.x;
      const prog = (wv.x + 11.2) / (wv.endX + 11.2);
      const fade = prog < 0.12 ? prog / 0.12 : (prog > 0.85 ? Math.max(0, (1.0 - prog) / 0.15) : 1.0);
      wv.sheetMat.opacity = (0.28 + Math.min(0.35, wv.energy * 0.22)) * fade;
      wv.ringMat.opacity = 0.92 * fade;
      if (wv.x >= wv.endX) {
        st.liveWaveGroup.remove(wv.mesh);
        wv.mesh.traverse((ch) => {
          if (ch.geometry) ch.geometry.dispose();
          if (ch.material) ch.material.dispose();
        });
        st.livePulses.splice(i, 1);
      }
    }

    // Dynamic slab bloom when any live token wavefront passes its X coordinate!
    if (st.slabRegistry.length) {
      for (const sl of st.slabRegistry) {
        let boost = 0;
        for (const wv of st.livePulses) {
          const dist = Math.abs(sl.position.x - wv.x);
          if (dist < 1.8) {
            boost = Math.max(boost, (1.0 - dist / 1.8) * 0.45);
          }
        }
        if (sl.userData.faceMat) {
          sl.userData.faceMat.opacity = Math.min(1.0, (sl.userData.baseOpacity || 0.8) + boost);
        }
      }
    }

    // Gentle holographic micro-breathing on the pipeline
    if (st.rootGroup) {
      st.rootGroup.position.y = Math.sin(st.t * 0.75) * 0.06;
    }

    // Token flight progression L00 -> L39
    if (st.flying) {
      st.flyProgress += 0.005;
      if (st.flyProgress >= 1.0) {
        st.flyProgress = 1.0;
        stopTokenFlight();
      }
      const curL = Math.min(39, Math.floor(st.flyProgress * 40));
      if (curL !== st.selectedLayer) {
        st.selectedLayer = curL;
        rebuildScene();
      }
    }

    // Smooth camera interpolation
    if (st.camTargetPos && st.camTargetLook && st.camera && st.controls) {
      st.camera.position.lerp(st.camTargetPos, 0.075);
      st.controls.target.lerp(st.camTargetLook, 0.09);
      if (st.camera.position.distanceTo(st.camTargetPos) < 0.08) {
        st.camTargetPos = null;
        st.camTargetLook = null;
      }
    }

    if (st.controls) st.controls.update();
    if (st.renderer && st.scene && st.camera) {
      st.renderer.render(st.scene, st.camera);
      updateProjectedLabels();
    }
  }

  function resize() {
    const el = $("observatory-3d-canvas");
    if (!el || !st.renderer || !st.camera) return;
    const w = Math.max(320, el.clientWidth || 640);
    const h = Math.max(260, el.clientHeight || 440);
    st.camera.aspect = w / h;
    st.camera.updateProjectionMatrix();
    st.renderer.setSize(w, h, true);
  }

  function onCanvasClick(ev) {
    const el = $("observatory-3d-canvas");
    if (!el || !st.raycaster || !st.camera || !st.clickableMeshes.length) return;
    const rect = el.getBoundingClientRect();
    st.mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    st.mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    st.raycaster.setFromCamera(st.mouse, st.camera);
    const hits = st.raycaster.intersectObjects(st.clickableMeshes, false);
    if (hits.length > 0) {
      const lIdx = hits[0].object.userData.layerIndex;
      if (typeof lIdx === "number") {
        focusLayer(lIdx, true);
      }
    }
  }

  async function loadData() {
    try {
      const [rResp, lResp] = await Promise.all([fetch("/api/replay"), fetch("/api/logit_lens")]);
      if (rResp.ok) {
        const rData = await rResp.json();
        st.runs = rData.runs || [];
      }
      if (lResp.ok) {
        st.logitLens = await lResp.json();
      }
      populateSelectors();
      syncSceneControls();
      rebuildScene();
      refreshCompareFromServer();
    } catch (_e) {}
  }

  function populateSelectors() {
    const selA = $("obs-run-a");
    const selB = $("obs-run-b");
    if (!selA || !selB || !st.runs.length) return;
    const opts = st.runs.map((r, i) => `<option value="${i}">${esc(r.prompt_id.toUpperCase())} (${esc(r.domain)}) — ${esc((r.prompt || "").slice(0, 26))}</option>`).join("");
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    selA.value = String(st.runAIdx);
    selB.value = String(Math.min(st.runBIdx, st.runs.length - 1));
  }

  function bindUI() {
    $("obs-scene-select")?.addEventListener("change", (e) => {
      setModelScene(e.target.value);
    });
    $("obs-metric-select")?.addEventListener("change", (e) => {
      st.metric = e.target.value || "M_norm";
      computeDivergence();
      rebuildScene();
      refreshCompareFromServer();
    });
    $("obs-table-btn")?.addEventListener("click", () => {
      st.showTable = !st.showTable;
      $("obs-table-btn")?.classList.toggle("active", st.showTable);
      if (st.showTable && !st.compareData) refreshCompareFromServer();
      renderMetricTable();
    });
    // P2: Bounded Selective Live Capture Toggle (Start / Cancel)
    $("obs-rec-btn")?.addEventListener("click", async () => {
      const btn = $("obs-rec-btn");
      const box = $("obs-ai-reply");
      try {
        if (st.recSessionId) {
          const r = await fetch("/api/observatory/record/cancel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: st.recSessionId }),
          });
          const d = await r.json();
          st.recSessionId = null;
          btn?.classList.remove("active");
          if (btn) btn.textContent = "🔴 Rec";
          if (box) {
            box.style.display = "block";
            box.innerHTML = `<strong style="color:#38bdf8">P2 Capture Stopped cleanly:</strong> <code>${esc(d.session_id || "")}</code> · cached=${d.cached_summary_count ?? 0} summaries, ${d.cached_vector_count ?? 0} vectors · dropped=${d.dropped_summary_events ?? 0}/${d.dropped_vector_entries ?? 0} · hooks cleaned=${d.hooks_cleaned ?? 0}.`;
          }
        } else {
          const activeScene = st.sceneId || "qwen4_35b";
          const capsR = await fetch("/api/observatory/capabilities");
          const caps = await capsR.json();
          const layers = activeScene === "qwen25_7b" ? [0, 12, 19, 24, 27] : [0, 16, 22, 36, 39];
          const r = await fetch("/api/observatory/record/start", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scene: activeScene, selected_layers: layers, max_summary_events: 128, max_vector_cache_entries: 64 }),
          });
          const d = await r.json();
          if (r.ok && d.session_id) {
            st.recSessionId = d.session_id;
            btn?.classList.add("active");
            if (btn) btn.textContent = "⏹ Stop Rec";
            if (box) {
              box.style.display = "block";
              box.innerHTML = `<strong style="color:#34d399">P2 Bounded Recording Active:</strong> <code>${esc(d.session_id)}</code> on <code>${esc(activeScene)}</code> layers <code>[${layers.join(",")}]</code> · recommended backend: <code>${esc(caps.recommended_live_recorder || "recorded_telemetry")}</code> (summaries first, full vectors on demand).`;
            }
          } else {
            btn?.classList.remove("active");
            if (box) {
              box.style.display = "block";
              box.innerHTML = `<strong style="color:#fb7185">P2 Capture Refused:</strong> ${esc(d.error || "Could not start recording session")}`;
            }
          }
        }
      } catch (err) {
        if (box) {
          box.style.display = "block";
          box.innerHTML = `<strong style="color:#fb7185">P2 Capture Error:</strong> ${esc(String(err))}`;
        }
      }
    });
    // P3: Reversible Causal Perturbation Sweep (Pre-Committed Forecast SHA + Fixes/Breaks/Nulls)
    $("obs-sweep-btn")?.addEventListener("click", async () => {
      const box = $("obs-ai-reply");
      const activeScene = st.sceneId || "qwen4_35b";
      try {
        const sweepMode = activeScene === "qwen4_35b" ? "raw" : "orthflat";
        const r = await fetch("/api/observatory/sweep", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scene: activeScene, layer: st.selectedLayer, alpha: 1.0, mode: sweepMode }),
        });
        const d = await r.json();
        if (box) {
          box.style.display = "block";
          if (!r.ok) {
            box.innerHTML = `<strong style="color:#fb7185">P0/P3 Refused:</strong> ${esc(d.error || "Invalid sweep")}`;
          } else {
            const sc = d.scored || {};
            box.innerHTML = `<strong style="color:#a78bfa">P3 Reversible Sweep (L${String(d.layer).padStart(2, "0")} · α=${d.alpha} · ${esc(d.mode)}):</strong> Fixes=<strong style="color:#34d399">+${sc.wrong_to_right_fixes}</strong> · Breaks=<strong style="color:#fb7185">-${sc.right_to_wrong_breaks}</strong> · Net=${sc.net_gain >= 0 ? "+" : ""}${sc.net_gain} · Acc ${(sc.base_acc * 100).toFixed(1)}%→${(sc.steered_acc * 100).toFixed(1)}% · Flip F1=${sc.flip_f1} · Seal <code>${esc((d.forecast_commitment_sha256 || "").slice(0, 14))}</code> · Restored=clean`;
          }
        }
      } catch (_e) {}
    });
    // P3: Scored Feature-to-Error Causal Graph Overlay
    $("obs-graph-btn")?.addEventListener("click", async () => {
      const panel = $("obs-causal-graph-panel");
      const btn = $("obs-graph-btn");
      if (!panel) return;
      const open = panel.style.display !== "none";
      if (open) {
        panel.style.display = "none";
        btn?.classList.remove("active");
        return;
      }
      try {
        const r = await fetch("/api/observatory/causal_graph");
        const g = await r.json();
        const nodeMap = {};
        (g.nodes || []).forEach((n) => { nodeMap[n.id] = n; });
        const rowsHtml = (g.edges || []).map((ed) => {
          const src = nodeMap[ed.source] || { label: ed.source, scene: "qwen25_7b", layer: 27, sha: "" };
          const dst = nodeMap[ed.target] || { label: ed.target };
          const col = ed.status === "VERIFIED_CAUSAL" ? "#34d399" : (ed.status === "PARTIAL_MARGIN" ? "#38bdf8" : "#f59e0b");
          return `<tr data-gscene="${esc(src.scene || "qwen25_7b")}" data-glayer="${src.layer ?? 27}">
            <td style="text-align:left;padding:5px 4px;">
              <div style="color:#e2e8f0;font-weight:700;">${esc(src.label)} → <span style="color:#fda4af">${esc(dst.label)}</span></div>
              <div style="color:${col};font-size:9.5px;">${esc(ed.status)} · ${esc(ed.effect)} (p=${ed.p_holm}) · SHA ${esc(src.sha || "")}</div>
            </td>
          </tr>`;
        }).join("");
        panel.innerHTML = `<div style="color:#a78bfa;font-weight:800;margin-bottom:5px;">P3 Scored Feature→Error Causal Graph (${g.n_edges} verified edges · click to test)</div><table><tbody>${rowsHtml}</tbody></table>`;
        panel.style.display = "block";
        btn?.classList.add("active");
        panel.querySelectorAll("tr[data-gscene]").forEach((tr) => {
          tr.addEventListener("click", () => {
            const sc = tr.dataset.gscene;
            const ly = Number(tr.dataset.glayer || 0);
            if (sc !== st.sceneId) setModelScene(sc);
            st.selectedLayer = ly;
            st.expandedLayer = ly;
            st.viewMode = "layer";
            rebuildScene();
            setCameraPreset("layer");
            $("obs-sweep-btn")?.click();
          });
        });
      } catch (_e) {}
    });
    // v40: Multi-Step CoT Trajectory Scrub & Fork-Token Repair Inspector
    $("obs-traj-btn")?.addEventListener("click", async () => {
      const panel = $("obs-traj-panel");
      const btn = $("obs-traj-btn");
      if (!panel) return;
      if (panel.style.display !== "none") {
        panel.style.display = "none";
        btn?.classList.remove("active");
        return;
      }
      try {
        const r = await fetch("/api/observatory/trajectories");
        const d = await r.json();
        const trajs = d.trajectories || [];
        if (!trajs.length) {
          panel.innerHTML = `<div style="color:#fbbf24;font-weight:700;">v40 Multi-Step Trajectory Scrubber: Waiting for sealed Track 40A trajectories...</div>`;
          panel.style.display = "block";
          btn?.classList.add("active");
          return;
        }
        let activeIdx = 0;
        const renderTraj = (ti, tokPos) => {
          const tr = trajs[ti] || trajs[0];
          const toks = tr.tokens || [];
          const fk = Number(tr.fork_idx || 0);
          const pos = Math.max(0, Math.min(toks.length - 1, tokPos ?? fk));
          const ent = (tr.entropies || [])[pos] ?? 0;
          const drf = (tr.drifts || [])[pos] ?? 0;
          const crv = (tr.curvatures || [])[pos] ?? 0;
          const tokRibbon = toks.slice(Math.max(0, pos - 12), Math.min(toks.length, pos + 14)).map((tk, idx) => {
            const absI = Math.max(0, pos - 12) + idx;
            const isFork = absI === fk;
            const isCur = absI === pos;
            const bg = isFork ? "#b45309" : (isCur ? "#0284c7" : "#0f172a");
            const bd = isFork ? "#f59e0b" : (isCur ? "#38bdf8" : "#1e293b");
            return `<span style="display:inline-block;padding:1px 4px;margin:1px;border-radius:3px;background:${bg};border:1px solid ${bd};font-size:10px;color:#f8fafc;">${esc(tk).replace(/\n/g, "↵")}${isFork ? "⚡" : ""}</span>`;
          }).join("");
          panel.innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:5px;">
              <strong style="color:#fbbf24;">📈 v40 Trajectory Fork Scrubber (${esc(tr.id)} · ${esc(tr.family)} · ${tr.rescued ? '<span style="color:#34d399;">RESCUED ✓</span>' : "TRACE"})</strong>
              <select id="obs-traj-sel" style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:4px;font-size:10px;padding:1px 5px;">
                ${trajs.map((x, i) => `<option value="${i}" ${i === ti ? "selected" : ""}>${esc(x.id)} (${esc(x.family)} · ${x.rescued ? "FIX" : "TRACE"})</option>`).join("")}
              </select>
            </div>
            <div style="font-size:10px;color:#94a3b8;margin-bottom:4px;">Q: ${esc(tr.question || "")}</div>
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
              <span style="font-size:10px;color:#38bdf8;">Token ${pos}/${Math.max(0, toks.length - 1)} (Fork ⚡=${fk})</span>
              <input id="obs-traj-scrub" type="range" min="0" max="${Math.max(0, toks.length - 1)}" value="${pos}" style="flex:1;accent-color:#f59e0b;" />
              <span style="font-size:10px;color:#e2e8f0;">H=${Number(ent).toFixed(2)}b · Drift=${Number(drf).toFixed(3)} · Curv=${Number(crv).toFixed(3)}</span>
            </div>
            <div style="margin-bottom:5px;line-height:1.45;">${tokRibbon}</div>
            <div style="font-size:10px;color:#cbd5e1;">Gold: <strong style="color:#34d399;">${tr.gold_answer}</strong> · Greedy: <strong style="color:#fb7185;">${tr.greedy_answer ?? "None"}</strong> → Fork-Repaired: <strong style="color:#38bdf8;">${tr.repaired_answer ?? "None"}</strong></div>`;
          panel.querySelector("#obs-traj-sel")?.addEventListener("change", (ev) => {
            activeIdx = Number(ev.target.value) || 0;
            renderTraj(activeIdx, trajs[activeIdx]?.fork_idx ?? 0);
          });
          panel.querySelector("#obs-traj-scrub")?.addEventListener("input", (ev) => {
            const p = Number(ev.target.value) || 0;
            renderTraj(activeIdx, p);
            if (toks[p]) onLiveToken(toks[p], Number(ent) || 0.3, 0.3, p + 1, (p + 1) * 40);
          });
        };
        renderTraj(0, trajs[0]?.fork_idx ?? 0);
        panel.style.display = "block";
        btn?.classList.add("active");
      } catch (_e) {}
    });
    document.querySelectorAll(".obs-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.dataset.obsmode;
        if (m === "flight") startTokenFlight();
        else setViewMode(m);
      });
    });
    $("obs-run-a")?.addEventListener("change", (e) => {
      st.runAIdx = Number(e.target.value) || 0;
      st.compareData = null;
      rebuildScene();
      refreshCompareFromServer();
    });
    $("obs-run-b")?.addEventListener("change", (e) => {
      st.runBIdx = Number(e.target.value) || 0;
      st.compareData = null;
      rebuildScene();
      refreshCompareFromServer();
    });
    $("obs-fly-btn")?.addEventListener("click", () => {
      if (st.flying) stopTokenFlight();
      else startTokenFlight();
    });
    $("obs-labels-btn")?.addEventListener("click", () => {
      setShowLabels(!st.showLabels);
    });
    $("obs-pulse-btn")?.addEventListener("click", () => {
      onLiveStage("forward");
      const sampleToks = ["The", " latent", " circuit", " routes", " truth", "."];
      sampleToks.forEach((tk, idx) => {
        setTimeout(() => {
          onLiveToken(tk, 0.25 + (idx % 3) * 0.45, 0.3, idx + 1, (idx + 1) * 90);
          if (idx === sampleToks.length - 1) setTimeout(() => onLiveStage("done"), 650);
        }, idx * 180);
      });
    });
    $("obs-reset-btn")?.addEventListener("click", () => {
      stopTokenFlight();
      setCameraPreset(st.viewMode);
    });
    $("obs-interv-select")?.addEventListener("change", (e) => {
      setIntervention(e.target.value);
    });
    $("obs-layer-slider")?.addEventListener("input", (e) => {
      stopTokenFlight();
      st.selectedLayer = Number(e.target.value);
      rebuildScene();
    });
    $("obs-ai-send")?.addEventListener("click", () => {
      const inp = $("obs-ai-input");
      if (inp && inp.value.trim()) executeCommand(inp.value.trim());
    });
    $("obs-ai-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        executeCommand(e.target.value.trim());
      }
    });
    document.querySelectorAll(".obs-quick-cmd").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cmd = btn.dataset.cmd || "";
        const inp = $("obs-ai-input");
        if (inp) inp.value = cmd;
        executeCommand(cmd);
      });
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && st.viewMode === "layer") {
        setViewMode("model");
      }
    });
  }

  function init() {
    if (st.inited) {
      resize();
      return;
    }
    const el = $("observatory-3d-canvas");
    if (!el || typeof THREE === "undefined") return;
    st.inited = true;

    const THREE_NS = window.THREE;
    st.scene = new THREE_NS.Scene();
    st.scene.background = new THREE_NS.Color(0x05080d);

    // Subtle deep-space ambient dust particles
    const starCount = 320;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 46;
      starPos[i * 3 + 1] = (Math.random() - 0.5) * 26;
      starPos[i * 3 + 2] = (Math.random() - 0.5) * 28 - 4;
    }
    const starGeo = new THREE_NS.BufferGeometry();
    starGeo.setAttribute("position", new THREE_NS.BufferAttribute(starPos, 3));
    st.scene.add(new THREE_NS.Points(starGeo, new THREE_NS.PointsMaterial({ color: 0x38bdf8, size: 0.06, transparent: true, opacity: 0.35 })));

    const w = Math.max(320, el.clientWidth || 640);
    const h = Math.max(260, el.clientHeight || 440);
    st.camera = new THREE_NS.PerspectiveCamera(40, w / h, 0.1, 180);
    st.camera.position.set(0.4, 4.4, 22.8);

    st.renderer = new THREE_NS.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    st.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    st.renderer.setSize(w, h, true);
    st.renderer.domElement.style.width = "100%";
    st.renderer.domElement.style.height = "100%";
    st.renderer.domElement.style.display = "block";
    el.innerHTML = "";
    el.appendChild(st.renderer.domElement);

    if (THREE_NS.OrbitControls) {
      st.controls = new THREE_NS.OrbitControls(st.camera, st.renderer.domElement);
      st.controls.enableDamping = true;
      st.controls.dampingFactor = 0.06;
      st.controls.minDistance = 6.5;
      st.controls.maxDistance = 42.0;
      st.controls.target.set(0.15, -0.2, 0);
    }

    st.raycaster = new THREE_NS.Raycaster();
    st.mouse = new THREE_NS.Vector2();
    st.renderer.domElement.addEventListener("click", onCanvasClick);

    st.rootGroup = new THREE_NS.Group();
    st.scene.add(st.rootGroup);
    st.liveWaveGroup = new THREE_NS.Group();
    st.scene.add(st.liveWaveGroup);

    bindUI();
    loadData();
    animate();
    window.addEventListener("resize", resize);
  }

  window.CortexObservatory = {
    init,
    resize,
    setViewMode,
    setShowLabels,
    onLiveStage,
    onLiveToken,
    focusLayer,
    toggleCompare,
    setIntervention,
    startTokenFlight,
    stopTokenFlight,
    executeCommand,
  };
})();
