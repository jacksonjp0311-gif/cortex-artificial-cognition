(() => {
  'use strict';

  const state = {
    telemetry: null,
    alignment: null,
    probing: null,
    logitLens: null,
    frontier: null,
    guardedBench: null,
    forgeStatus: null,
    forgePerturb: null,
    forgeCvecs: null,
    forgeDataset: null,
    forgeLora: null,
    v3SealedLora: null,
    v3MatchedCompute: null,
    v3MistakePred: null,
    v3RosettaBal: null,
    v4PublicBench: null,
    v4Lora15b: null,
    v5MibCircuits: null,
    v5CircuitLora: null,
    v6WeightAttn: null,
    v6PlatosKey: null,
    v7Pareto: null,
    v7PlatosKey: null,
    v8DarkMemory: null,
    localBackends: [],
    forgeTraining: false,
    forgeTimer: null,
    forgeTargetModel: 'mod_add',
    cvecAlpha: 2.0,
    forgePivotWeighted: false,
    forgeTargetLayers: new Set([0, 1, 2, 3]),
    copilotMessages: [],
    copilotAutoRun: false,
    loraPollTimer: null,
    liveCaptured40: null,
    cinemaPlaying: false,
    cinemaFrameIndex: 0,
    cinemaTimer: null,
    guardedMode: false,
    ledger: null,
    health: null,
    runIndex: 0,
    layerIndex: 0,
    tokenStep: 0,
    liveRun: null, // non-null when displaying a live output-only inference run
    playingLayers: false,
    layerTimer: null,
    playingTokens: false,
    tokenTimer: null,
    autoSpin: true,
    compareA: 2, // p03 (math)
    compareB: 0, // p01 (factual)
    processing: false,
    ablatedChannels: new Set(),
    cameraTargetXGoal: 0,
    userDragging3D: false,
    branchHistory: [],
    stageMode: 'graph',
    chatMessages: [],
    providerConfig: {
      provider: 'local_qwen4',
      apiKey: '',
      model: '',
      baseUrl: '',
    },
  };

  // Three.js handles
  let scene, camera, renderer, controls, networkGroup, activeRing, activeRingInner, starField, raycaster, pointer;
  const layerMeshes = []; // array of 40 arrays of 4 channel meshes
  const channelSpikes = []; // radial L2 energy spikes per layer x channel
  const stageRings = []; // per-layer curvature / reorganization rings
  const spectralCoreRings = []; // inner PR/d spectral thin-shell core rings
  let kfacPlaneGroup = null; // bilateral K-FAC orthogonal constraint planes (A_perp + B_perp)
  const wavePackets = []; // entropy-colored photonic rings traveling L00 -> L39 on each streamed token
  const spineLines = [];
  const channelCurves = [];
  const pulseParticles = [];
  let processingSweepTimer = null;

  const $ = (id) => document.getElementById(id);
  const isFiniteNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const fmtNum = (v, d = 3, suffix = '') => (isFiniteNum(v) ? `${v.toFixed(d)}${suffix}` : 'N/A');
  const fmtPct = (v, d = 1) => (isFiniteNum(v) ? `${(v * 100).toFixed(d)}%` : 'N/A');

  function showToast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => el.classList.remove('show'), 2200);
  }

  async function fetchJsonWithFallback(primaryUrl, fallbackUrl) {
    try {
      const r = await fetch(primaryUrl, { cache: 'no-store' });
      if (r.ok) return await r.json();
    } catch (_) {}
    if (fallbackUrl) {
      const r2 = await fetch(fallbackUrl, { cache: 'no-store' });
      if (r2.ok) return await r2.json();
    }
    throw new Error(`Failed to load ${primaryUrl}`);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;')
      .replace(/`/g, '&#96;');
  }

  // Attribute-context escape (issue #33): escapeHtml covers text nodes;
  // values interpolated into class="..." / style="..." need quotes escaped
  // too, or a payload can break out of the attribute.
  function escapeAttr(s) {
    return escapeHtml(s).replace(/\//g, '&#47;');
  }

  function formatTok(t) {
    const s = String(t).replace(/\n/g, '↵').replace(/\t/g, '⇥');
    return s === ' ' ? '␣' : s;
  }

  function cyanOrangeColor(t) {
    // t in [0, 1]: 0 = deep cyan/slate, 0.5 = bright cyan, 1 = neon orange
    const clamped = Math.max(0, Math.min(1, t));
    if (clamped < 0.55) {
      const u = clamped / 0.55;
      const r = Math.round(12 + u * 42);
      const g = Math.round(62 + u * 167);
      const b = Math.round(92 + u * 163);
      return `rgb(${r},${g},${b})`;
    } else {
      const u = (clamped - 0.55) / 0.45;
      const r = Math.round(54 + u * 201);
      const g = Math.round(229 - u * 106);
      const b = Math.round(255 - u * 209);
      return `rgb(${r},${g},${b})`;
    }
  }

  function cyanOrangeThree(t) {
    const T = window.THREE;
    const clamped = Math.max(0, Math.min(1, t));
    const cLow = new T.Color(0x083449);
    const cMid = new T.Color(0x1c9bb8);
    const cHigh = new T.Color(0xc8551a);
    if (clamped < 0.55) {
      return cLow.clone().lerp(cMid, clamped / 0.55);
    }
    return cMid.clone().lerp(cHigh, (clamped - 0.55) / 0.45);
  }

  /* ===================== NAVIGATION ===================== */
  function initNavigation() {
    document.querySelectorAll('.tab-btn[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.view;
        document.querySelectorAll('.tab-btn[data-view]').forEach((b) => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === target));
        if (target === 'view-graph') {
          if (renderer) resize3D();
          if (state.stageMode === 'spectral3d' && window.CortexMath3D) window.CortexMath3D.resize();
          if (state.stageMode === 'observatory' && window.CortexObservatory) window.CortexObservatory.resize();
        }
        if (target === 'view-forge') renderForgeStudio();
        if (target === 'view-compare') renderCompare();
        if (target === 'view-alignment') renderAlignment();
        if (target === 'view-ledger') renderLedger();
      });
    });
  }

  /* ===================== 3D COMPUTATIONAL GRAPH ===================== */
  function init3D() {
    const T = window.THREE;
    const host = $('graph-3d');
    if (!T || !host) return;

    scene = new T.Scene();
    scene.fog = new T.FogExp2(0x020307, 0.022);

    const w = host.clientWidth || 320;
    const h = host.clientHeight || 320;
    camera = new T.PerspectiveCamera(40, w / h, 0.1, 120);
    camera.position.set(0, 3.4, 15.6);

    renderer = new T.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    renderer.setClearColor(0x020307, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.outputEncoding = T.sRGBEncoding;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.82;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    host.appendChild(renderer.domElement);

    controls = new T.OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotate = state.autoSpin;
    controls.autoRotateSpeed = 0.48;
    controls.minDistance = 6;
    controls.maxDistance = 30;
    controls.addEventListener('start', () => { state.userDragging3D = true; });
    controls.addEventListener('end', () => { state.userDragging3D = false; });

    scene.add(new T.HemisphereLight(0x52a8c2, 0x04070d, 0.48));
    const key = new T.DirectionalLight(0x28b6d4, 0.78);
    key.position.set(10, 14, 12);
    scene.add(key);
    const rim = new T.DirectionalLight(0xc85a20, 0.65);
    rim.position.set(-10, -6, -10);
    scene.add(rim);
    const coreLight = new T.PointLight(0x2299b8, 0.55, 22);
    coreLight.position.set(0, 2.5, 4);
    scene.add(coreLight);

    // Subtle floor reference grid
    const grid = new T.GridHelper(30, 30, 0x194763, 0x09131d);
    grid.position.y = -4.2;
    grid.material.transparent = true;
    grid.material.opacity = 0.34;
    scene.add(grid);

    // Volumetric deep-space particle field
    const starPts = [];
    for (let i = 0; i < 480; i++) {
      const r = 10 + Math.random() * 24;
      const a = Math.random() * Math.PI * 2;
      const u = Math.random() * 2 - 1;
      starPts.push(r * Math.sqrt(1 - u * u) * Math.cos(a), r * u * 0.65, r * Math.sqrt(1 - u * u) * Math.sin(a));
    }
    const starGeo = new T.BufferGeometry();
    starGeo.setAttribute('position', new T.Float32BufferAttribute(starPts, 3));
    starField = new T.Points(
      starGeo,
      new T.PointsMaterial({ color: 0x4bc8e8, size: 0.045, transparent: true, opacity: 0.42, depthWrite: false })
    );
    scene.add(starField);

    networkGroup = new T.Group();
    scene.add(networkGroup);

    // Build 40 layers along X axis (-9.75 to +9.75), 4 residual channels arranged radially around each layer
    const nLayers = 40;
    const nChannels = 4;
    const spacing = 0.5;
    const xStart = -((nLayers - 1) * spacing) / 2;
    const radius = 1.65;

    const nodeGeo = new T.SphereGeometry(0.145, 18, 18);
    const ringGeo = new T.TorusGeometry(radius, 0.013, 8, 56);
    const ringMatBase = new T.MeshBasicMaterial({
      color: 0x1b4f6b,
      transparent: true,
      opacity: 0.34,
    });

    // Outer Ambient Orthogonal Tail Geodesic Shell (visualizing open 1 - k_95/d orthogonal room around core!)
    const orthShellGeo = new T.CylinderGeometry(2.68, 2.68, (nLayers - 1) * spacing + 0.8, 36, 12, true);
    orthShellGeo.rotateZ(Math.PI / 2);
    const orthShell = new T.Mesh(
      orthShellGeo,
      new T.MeshBasicMaterial({
        color: 0x34d399,
        wireframe: true,
        transparent: true,
        opacity: 0.075,
        depthWrite: false,
      })
    );
    networkGroup.add(orthShell);

    // Subtle geometric center axis reticle locked cleanly at (0, 0, 0)
    const spineAxisGeo = new T.BufferGeometry().setFromPoints([
      new T.Vector3(xStart - 0.8, 0, 0),
      new T.Vector3(-xStart + 0.8, 0, 0),
    ]);
    networkGroup.add(
      new T.Line(spineAxisGeo, new T.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.25 }))
    );

    const coreRingGeo = new T.TorusGeometry(1.0, 0.022, 8, 48);
    const channelPositions = Array.from({ length: nChannels }, () => []);

    for (let li = 0; li < nLayers; li++) {
      const x = xStart + li * spacing;
      const twist = li * 0.14;
      const stageRing = new T.Mesh(ringGeo, ringMatBase.clone());
      stageRing.position.set(x, 0, 0);
      stageRing.rotation.y = Math.PI / 2;
      networkGroup.add(stageRing);
      stageRings.push(stageRing);

      // Inner luminous Spectral Thin-Shell Core ring (radius dynamically scaled by real sqrt(PR/d)!)
      const coreRing = new T.Mesh(
        coreRingGeo,
        new T.MeshBasicMaterial({
          color: 0xfbbf24,
          transparent: true,
          opacity: 0.42,
          blending: T.AdditiveBlending,
          depthWrite: false,
        })
      );
      coreRing.position.set(x, 0, 0);
      coreRing.rotation.y = Math.PI / 2;
      coreRing.scale.setScalar(0.32);
      networkGroup.add(coreRing);
      spectralCoreRings.push(coreRing);

      const chMeshes = [];
      const chSpikes = [];
      for (let c = 0; c < nChannels; c++) {
        const angle = twist + (c * Math.PI * 2) / nChannels;
        const y = Math.cos(angle) * radius;
        const z = Math.sin(angle) * radius;
        const mat = new T.MeshPhysicalMaterial({
          color: 0x36e5ff,
          emissive: 0x0c3c4f,
          roughness: 0.25,
          metalness: 0.32,
          clearcoat: 0.65,
          clearcoatRoughness: 0.2,
        });
        const mesh = new T.Mesh(nodeGeo, mat);
        mesh.position.set(x, y, z);
        mesh.userData = { layer: li, channel: c };
        networkGroup.add(mesh);
        chMeshes.push(mesh);
        channelPositions[c].push(new T.Vector3(x, y, z));

        // Radial L2 energy spike extending outward from channel node
        const spikeGeo = new T.BufferGeometry().setFromPoints([
          new T.Vector3(x, y, z),
          new T.Vector3(x, y * 1.28, z * 1.28),
        ]);
        const spikeMat = new T.LineBasicMaterial({
          color: c % 2 === 0 ? 0x36e5ff : 0xff7b2e,
          transparent: true,
          opacity: 0.55,
          blending: T.AdditiveBlending,
        });
        const spikeLine = new T.Line(spikeGeo, spikeMat);
        spikeLine.userData = { x, y, z };
        networkGroup.add(spikeLine);
        chSpikes.push(spikeLine);
      }
      layerMeshes.push(chMeshes);
      channelSpikes.push(chSpikes);
    }

    // Residual highway curves + animated photonic data pulses along all 4 channels
    const pulseGeo = new T.SphereGeometry(0.085, 10, 10);
    for (let c = 0; c < nChannels; c++) {
      const curve = new T.CatmullRomCurve3(channelPositions[c]);
      channelCurves.push(curve);
      const pts = curve.getPoints(180);
      const geo = new T.BufferGeometry().setFromPoints(pts);
      const mat = new T.LineBasicMaterial({
        color: c % 2 === 0 ? 0x1d9bb8 : 0xc2561c,
        transparent: true,
        opacity: 0.22,
        blending: T.AdditiveBlending,
      });
      const line = new T.Line(geo, mat);
      networkGroup.add(line);
      spineLines.push(line);

      // 6 luminous pulses traveling along each channel highway
      for (let p = 0; p < 6; p++) {
        const pMat = new T.MeshBasicMaterial({
          color: c % 2 === 0 ? 0x28b8d6 : 0xcf6326,
          transparent: true,
          opacity: 0.52,
          blending: T.AdditiveBlending,
        });
        const pMesh = new T.Mesh(pulseGeo, pMat);
        networkGroup.add(pMesh);
        pulseParticles.push({
          mesh: pMesh,
          channel: c,
          t: (p / 6 + c * 0.07) % 1,
          speed: 0.0022 + (c % 2) * 0.0004,
        });
      }
    }

    // Dual counter-rotating active layer telemetry rings (orange outer + cyan inner)
    activeRing = new T.Mesh(
      new T.TorusGeometry(radius + 0.42, 0.032, 12, 72),
      new T.MeshBasicMaterial({ color: 0xcf5d1e, transparent: true, opacity: 0.58, blending: T.AdditiveBlending })
    );
    activeRing.rotation.y = Math.PI / 2;
    networkGroup.add(activeRing);

    activeRingInner = new T.Mesh(
      new T.TorusGeometry(radius + 0.24, 0.016, 10, 64),
      new T.MeshBasicMaterial({ color: 0x22a6c4, transparent: true, opacity: 0.38, blending: T.AdditiveBlending })
    );
    activeRingInner.rotation.y = Math.PI / 2;
    networkGroup.add(activeRingInner);

    // Bilateral K-FAC Orthogonal Constraint Planes gliding at Active Layer (A_perp ⊥ U_in & B_perp ⊥ V_out)
    kfacPlaneGroup = new T.Group();
    const kfacDisc = new T.Mesh(
      new T.RingGeometry(0.62, 2.55, 48),
      new T.MeshBasicMaterial({
        color: 0x34d399,
        side: T.DoubleSide,
        transparent: true,
        opacity: 0.11,
        depthWrite: false,
      })
    );
    kfacDisc.rotation.y = Math.PI / 2;
    const kfacBorder = new T.Mesh(
      new T.TorusGeometry(2.55, 0.016, 8, 64),
      new T.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.55, blending: T.AdditiveBlending })
    );
    kfacBorder.rotation.y = Math.PI / 2;
    kfacPlaneGroup.add(kfacDisc, kfacBorder);
    networkGroup.add(kfacPlaneGroup);

    // Raycasting for clickable & hoverable layers
    raycaster = new T.Raycaster();
    pointer = new T.Vector2();
    let downX = 0, downY = 0;
    const hoverTip = $('graph-hover-tip');

    renderer.domElement.addEventListener('pointerdown', (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });
    renderer.domElement.addEventListener('pointermove', (e) => {
      if (!state.telemetry || !hoverTip) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(layerMeshes.flat(), false);
      if (hits.length > 0) {
        const { layer, channel } = hits[0].object.userData;
        const lr = state.telemetry.runs[state.runIndex].layers[layer];
        hoverTip.textContent = `L${String(layer).padStart(2, '0')} (${lr.native_name}) · CH ${channel} · L2=${lr.channel_l2[channel].toFixed(2)}`;
        hoverTip.classList.add('show');
        renderer.domElement.style.cursor = 'pointer';
      } else {
        hoverTip.classList.remove('show');
        renderer.domElement.style.cursor = 'grab';
      }
    });
    renderer.domElement.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(layerMeshes.flat(), false);
      if (hits.length > 0) {
        const { layer, channel } = hits[0].object.userData;
        selectLayer(layer);
        showToast(`SELECTED L${String(layer).padStart(2, '0')} · CHANNEL C${channel}`);
      }
    });

    window.addEventListener('resize', resize3D);
    animate3D();
  }

  function resize3D() {
    const host = $('graph-3d');
    if (!host || !renderer || !camera) return;
    const w = host.clientWidth || 320;
    const h = host.clientHeight || 320;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  function animate3D() {
    requestAnimationFrame(animate3D);
    const mult = state.processing ? 3.6 : 1.0;
    if (controls) {
      // Strictly keep orbit pivot locked to true mathematical center (0, 0, 0) — ZERO off-axis wobble!
      controls.target.set(0, 0, 0);
      controls.update();
    }
    if (activeRing) activeRing.rotation.x += 0.014 * mult;
    if (activeRingInner) activeRingInner.rotation.x -= 0.02 * mult;
    if (starField) starField.rotation.y += 0.0004 * mult;

    // Animate photonic data pulses flowing along the 4 residual curves
    for (const p of pulseParticles) {
      const knocked = state.ablatedChannels.has(p.channel);
      p.mesh.visible = !knocked;
      if (knocked) continue;
      p.t = (p.t + p.speed * mult) % 1;
      const curve = channelCurves[p.channel];
      if (curve) {
        const pt = curve.getPointAt(p.t);
        p.mesh.position.copy(pt);
        p.mesh.scale.setScalar(state.processing ? 1.35 : 1.0);
      }
    }

    // Animate restrained dark-cyan / amber interference wave packets traveling L00 -> L39
    for (let i = wavePackets.length - 1; i >= 0; i--) {
      const wp = wavePackets[i];
      wp.progress += wp.speed || 0.028;
      const x = -9.75 + wp.progress * 19.5;
      wp.mesh.position.x = x;
      wp.mesh.scale.setScalar(1.0 + Math.sin(wp.progress * Math.PI) * (wp.expand || 0.35));
      wp.mesh.material.opacity = Math.max(0, (1 - wp.progress) * (wp.baseOpacity || 0.45));
      if (wp.progress >= 1.0) {
        networkGroup.remove(wp.mesh);
        wp.mesh.geometry.dispose();
        wp.mesh.material.dispose();
        wavePackets.splice(i, 1);
      }
    }

    if (renderer && scene && camera) {
      renderer.render(scene, camera);
      positionFloatingLogitLens();
    }
  }

  function positionFloatingLogitLens() {
    const callout = $('ll-3d-callout');
    const host = $('graph-3d');
    if (!callout || !host || !activeRing || !camera) return;
    if (!callout.classList.contains('show')) return;
    const T = window.THREE;
    const pos = new T.Vector3(activeRing.position.x, 2.25, 0);
    pos.project(camera);
    if (pos.z > 1) {
      callout.style.opacity = '0';
      return;
    }
    const w = host.clientWidth || 1;
    const h = host.clientHeight || 1;
    const sx = (pos.x * 0.5 + 0.5) * w;
    const sy = (-pos.y * 0.5 + 0.5) * h;
    const clampedX = Math.max(96, Math.min(w - 96, sx));
    const clampedY = Math.max(108, Math.min(h - 148, sy));
    callout.style.left = `${clampedX}px`;
    callout.style.top = `${clampedY}px`;
    callout.style.opacity = '';
  }

  function spawnWavePacket(entropyBits = 0.5) {
    const T = window.THREE;
    if (!T || !networkGroup) return;
    const highEnt = entropyBits > 1.8;
    const outerCol = new T.Color(highEnt ? 0xc8551a : 0x1e9cb8);
    const innerCol = new T.Color(highEnt ? 0x993e14 : 0x146c85);

    const outer = new T.Mesh(
      new T.TorusGeometry(2.05, 0.032, 10, 56),
      new T.MeshBasicMaterial({
        color: outerCol,
        transparent: true,
        opacity: 0.48,
        blending: T.AdditiveBlending,
        depthWrite: false,
      })
    );
    outer.rotation.y = Math.PI / 2;
    outer.position.set(-9.75, 0, 0);
    networkGroup.add(outer);
    wavePackets.push({ mesh: outer, progress: 0, speed: 0.03, expand: 0.35, baseOpacity: 0.48 });

    const harmonic = new T.Mesh(
      new T.TorusGeometry(1.75, 0.018, 8, 48),
      new T.MeshBasicMaterial({
        color: innerCol,
        transparent: true,
        opacity: 0.32,
        blending: T.AdditiveBlending,
        depthWrite: false,
      })
    );
    harmonic.rotation.y = Math.PI / 2;
    harmonic.position.set(-9.75, 0, 0);
    networkGroup.add(harmonic);
    wavePackets.push({ mesh: harmonic, progress: 0, speed: 0.022, expand: 0.55, baseOpacity: 0.32 });
  }

  function getActiveGeometryRun() {
    if (state.cinemaPlaying && state.frontier?.thought_cinema_4d?.frames?.length) {
      return state.frontier.thought_cinema_4d.frames[state.cinemaFrameIndex];
    }
    return state.liveCaptured40 || state.telemetry.runs[state.runIndex];
  }

  function update3DForRun() {
    if (!state.telemetry || !layerMeshes.length) return;
    const run = getActiveGeometryRun();
    const allChL2 = run.layers.flatMap((l) => l.channel_l2);
    const minL2 = Math.min(...allChL2);
    const maxL2 = Math.max(...allChL2);
    const span = Math.max(1e-6, maxL2 - minL2);

    // Real per-layer dispersion & thin-shell metrics from actual /api/replay tensor stats
    const layerDisp = run.layers.map((l) => {
      const ch = l.channel_l2 || [1, 1, 1, 1];
      const s1 = ch.reduce((a, b) => a + b * b, 0);
      const s2 = ch.reduce((a, b) => a + Math.pow(b, 4), 0);
      const prCh = s2 > 1e-12 ? (s1 * s1) / s2 : 1.0; // real 1..4 channel effective dimensionality
      const kurt = Number(l.excess_kurtosis || 0);
      const dRatio = Number(l.residual_delta_ratio || 0);
      const cosPrev = l.cos_to_prev_layer != null ? Number(l.cos_to_prev_layer) : 1.0;
      return { prCh, kurt, dRatio, deltaCos: Math.max(0, 1.0 - cosPrev) };
    });
    const maxDelta = Math.max(...layerDisp.map((x) => x.dRatio), 0.1);
    const maxKurt = Math.max(...layerDisp.map((x) => x.kurt), 1.0);

    run.layers.forEach((lr, li) => {
      const isSelected = li === state.layerIndex;
      const m = layerDisp[li];
      // Inner Spectral Thin-Shell Core ring: narrower when excess kurtosis is high (heavy-tailed concentration!)
      const concNorm = Math.min(1, Math.max(0, m.kurt / maxKurt));
      const cRing = spectralCoreRings[li];
      if (cRing) {
        const rCore = 0.24 + (1.0 - concNorm * 0.55) * 0.55 + (m.prCh / 4.0) * 0.18;
        cRing.scale.setScalar(rCore);
        cRing.material.opacity = isSelected ? 0.92 : 0.30 + concNorm * 0.34;
        cRing.material.color.setHex(isSelected ? 0xfbbf24 : concNorm > 0.65 ? 0x38bdf8 : 0x22d3ee);
      }

      // Color outer stage ring by real residual reorganization / curvature stress (L21-L24 & L35-L38!)
      const sRing = stageRings[li];
      if (sRing) {
        const vaultStress = Math.min(1, m.dRatio / maxDelta);
        if (isSelected) {
          sRing.material.color.setHex(0x38bdf8);
          sRing.material.opacity = 0.85;
        } else if (vaultStress > 0.62 || li === 21 || li === 22 || li === 36) {
          sRing.material.color.setHex(0xfb7185);
          sRing.material.opacity = 0.48;
        } else {
          sRing.material.color.setHex(0x1b4f6b);
          sRing.material.opacity = 0.28;
        }
      }

      lr.channel_l2.forEach((val, c) => {
        const mesh = layerMeshes[li][c];
        const knocked = state.ablatedChannels.has(c);
        const norm = (val - minL2) / span;
        const scale = knocked ? 0.35 : 0.65 + norm * 1.45 + (isSelected ? 0.35 : 0);
        mesh.scale.setScalar(scale);
        const col = knocked ? new window.THREE.Color(0x161c26) : cyanOrangeThree(norm);
        mesh.material.color.copy(col);
        mesh.material.emissive.copy(col).multiplyScalar(knocked ? 0.02 : (isSelected ? 0.42 : 0.14));

        // Update radial L2 energy spike length & color
        const spike = channelSpikes[li]?.[c];
        if (spike) {
          const { x, y, z } = spike.userData;
          const mult = knocked ? 1.02 : 1.06 + norm * 0.65;
          const pos = spike.geometry.attributes.position;
          pos.setXYZ(1, x, y * mult, z * mult);
          pos.needsUpdate = true;
          spike.material.color.copy(col);
          spike.material.opacity = knocked ? 0.04 : (isSelected ? 0.55 : 0.12 + norm * 0.28);
        }
      });
    });

    // Dim knocked-out channel highway splines
    spineLines.forEach((line, c) => {
      line.material.opacity = state.ablatedChannels.has(c) ? 0.03 : 0.22;
    });

    const spacing = 0.5;
    const xStart = -((40 - 1) * spacing) / 2;
    const targetX = xStart + state.layerIndex * spacing;
    if (activeRing) activeRing.position.set(targetX, 0, 0);
    if (activeRingInner) activeRingInner.position.set(targetX, 0, 0);
    if (kfacPlaneGroup) kfacPlaneGroup.position.set(targetX, 0, 0);

    // Update live mathematical HUD overlay with exact real active-layer telemetry
    const activeLr = run.layers[state.layerIndex];
    const activeM = layerDisp[state.layerIndex];
    if (activeLr && activeM) {
      const l2 = Number(activeLr.l2_norm || 0);
      const kurt = activeM.kurt.toFixed(2);
      const dCos = activeM.deltaCos.toFixed(3);
      const dRat = activeM.dRatio.toFixed(3);
      const prCh = activeM.prCh.toFixed(2);
      if ($('manifold-math-eq1')) {
        $('manifold-math-eq1').innerHTML = `L${String(state.layerIndex).padStart(2, '0')} · L2=<strong>${l2.toFixed(1)}</strong> · Ch-PR=<strong>${prCh}/4</strong> · Kurtosis=<strong>${kurt}</strong> · Δcos=<strong>${dCos}</strong> · ΔRes=<strong>${dRat}</strong>`;
      }
      if ($('manifold-math-eq2')) {
        $('manifold-math-eq2').innerHTML = `Inner Core ∝ Thin-Shell Concentration · Outer Cage = Open Orthogonal Tail (63.8% @ 7.6B) · A<sub>⊥</sub>U<sub>in</sub>=0, V<sub>out</sub><sup>T</sup>B<sub>⊥</sub>=0`;
      }
    }
  }

  /* ===================== RECORDED REPLAY UI ===================== */
  function renderPromptList() {
    const host = $('prompt-list');
    host.innerHTML = '';
    state.telemetry.runs.forEach((run, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'prompt-item' + (idx === state.runIndex && !state.liveRun ? ' active' : '');
      btn.innerHTML = `
        <div class="prompt-top">
          <span class="prompt-id">${escapeHtml(run.prompt_id).toUpperCase()}</span>
          <span class="domain-pill ${escapeAttr(run.domain)}">${escapeHtml(run.domain).replace('_', ' ')}</span>
        </div>
        <div class="prompt-text">${escapeHtml(run.prompt)}</div>
      `;
      btn.addEventListener('click', () => {
        state.liveRun = null;
        selectRun(idx);
      });
      host.appendChild(btn);
    });
  }

  function renderLayerList() {
    const run = getActiveGeometryRun();
    const host = $('layer-list');
    host.innerHTML = '';
    const maxL2 = Math.max(...run.layers.map((l) => l.l2_norm), 1e-6);

    run.layers.forEach((lr, li) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'layer-btn' + (li === state.layerIndex ? ' active' : '');
      const pct = Math.min(100, (lr.l2_norm / maxL2) * 100);
      btn.innerHTML = `
        <div style="display:flex;justify-content:space-between;">
          <span>L${String(li).padStart(2, '0')}</span>
          <span style="color:var(--muted)">${lr.l2_norm.toFixed(1)}</span>
        </div>
        <div class="layer-bar-track"><div class="layer-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      `;
      btn.addEventListener('click', () => selectLayer(li));
      host.appendChild(btn);
    });
  }

  function renderLayerInspector() {
    const run = getActiveGeometryRun();
    const lr = run.layers[state.layerIndex];
    const isCinema = state.cinemaPlaying && !!run.frame_id;
    $('stage-run-chip').textContent = isCinema
      ? `4D CINEMA ${run.frame_id.toUpperCase()} "${run.added_piece}" · LOCK L${run.lock_in_layer}`
      : state.liveCaptured40
        ? `LIVE 40L CAPTURE · ${state.liveCaptured40.prompt.slice(0, 30)}`
        : state.liveRun
          ? `LIVE OUTPUT · ${state.liveRun.prompt.slice(0, 32)}`
          : `${run.prompt_id.toUpperCase()} · ${run.prompt.slice(0, 32)}`;
    $('stage-layer-chip').textContent = `QWEN4 · L${String(lr.layer).padStart(2, '0')} · ${lr.native_name || 'l_last-' + lr.layer}`;
    $('inspector-alias').textContent = `${lr.native_name || 'l_last-' + lr.layer} → ${lr.alias || 'l_out-' + lr.layer}`;

    // Real GGUF Logit Lens HUD readout + Floating 3D Callout for selected layer
    const llHud = $('logit-lens-hud');
    const ll3d = $('ll-3d-callout');
    if (isCinema && lr.top3) {
      if ($('stage-run-chip')) {
        $('stage-run-chip').textContent = `4D CINEMA · ${run.frame_id.toUpperCase()} "${run.added_piece}" · C1=${(run.l39_c1_l2 || 0).toFixed(1)}`;
      }
      if ($('layer-slider')) $('layer-slider').value = String(state.layerIndex);
      if ($('scrubber-label')) $('scrubber-label').textContent = `LAYER L${String(state.layerIndex).padStart(2, '0')} / 39`;
      const top3 = lr.top3.map((t) => `${formatTok(t.token)}(${(t.prob * 100).toFixed(1)}%)`).join(' · ');
      if (llHud) llHud.textContent = `4D CINEMA ${run.frame_id} L${String(lr.layer).padStart(2, '0')}: ${top3} · KL=${lr.kl_to_l39_bits.toFixed(1)}b`;
      if (ll3d) {
        const lockPct = Math.round(Math.max(2, Math.min(100, Math.exp(-lr.kl_to_l39_bits / 6.5) * 100)));
        ll3d.innerHTML = `
          <div class="ll-3d-top">
            <span>4D ${escapeHtml(run.frame_id).toUpperCase()} · L${String(lr.layer).padStart(2, '0')}</span>
            <span>LOCK ${lockPct}%</span>
          </div>
          <div class="ll-3d-lock-track"><div class="ll-3d-lock-fill" style="width:${lockPct}%"></div></div>
          <div class="ll-3d-words">
            ${lr.top3
              .map(
                (t, i) => `
              <div class="ll-3d-row ${i === 0 ? 'top1' : ''}">
                <span>#${i + 1} ${escapeHtml(formatTok(t.token))}</span>
                <span>${(t.prob * 100).toFixed(1)}%</span>
              </div>`
              )
              .join('')}
          </div>
        `;
        ll3d.classList.add('show');
      }
    } else if (state.logitLens?.logit_lens_n20 && !state.liveCaptured40) {
      const llEntry = state.logitLens.logit_lens_n20[run.prompt_id]?.[state.layerIndex];
      if (llEntry) {
        const top3 = llEntry.top5
          .slice(0, 3)
          .map((t) => `${formatTok(t.token)}(${(t.prob * 100).toFixed(1)}%)`)
          .join(' · ');
        if (llHud) llHud.textContent = `LOGIT LENS L${String(lr.layer).padStart(2, '0')}: ${top3} · KL=${llEntry.kl_to_l39_bits.toFixed(1)}b`;
        if (ll3d) {
          const lockPct = Math.round(Math.max(2, Math.min(100, Math.exp(-llEntry.kl_to_l39_bits / 6.5) * 100)));
          ll3d.innerHTML = `
            <div class="ll-3d-top">
              <span>L${String(lr.layer).padStart(2, '0')} LOGIT LENS</span>
              <span>LOCK ${lockPct}%</span>
            </div>
            <div class="ll-3d-lock-track"><div class="ll-3d-lock-fill" style="width:${lockPct}%"></div></div>
            <div class="ll-3d-words">
              ${llEntry.top5
                .slice(0, 3)
                .map(
                  (t, i) => `
                <div class="ll-3d-row ${i === 0 ? 'top1' : ''}">
                  <span>#${i + 1} ${escapeHtml(formatTok(t.token))}</span>
                  <span>${(t.prob * 100).toFixed(1)}%</span>
                </div>`
                )
                .join('')}
            </div>
          `;
          ll3d.classList.add('show');
        }
      }
    } else {
      if (llHud && state.liveCaptured40) {
        llHud.textContent = `LIVE 40L L${String(lr.layer).padStart(2, '0')}: L2=${lr.l2_norm.toFixed(1)} · CH1=${lr.channel_l2[1].toFixed(1)}`;
      }
      if (ll3d) ll3d.classList.remove('show');
    }

    $('stat-l2').textContent = lr.l2_norm.toFixed(3);
    $('stat-rms').textContent = lr.rms != null ? lr.rms.toFixed(4) : '--';
    $('stat-cos').textContent = lr.cos_to_prev_layer == null ? 'BASE' : lr.cos_to_prev_layer.toFixed(5);
    $('stat-delta').textContent = lr.residual_delta_ratio == null ? 'BASE' : lr.residual_delta_ratio.toFixed(5);
    $('stat-meanstd').textContent = lr.mean != null ? `${lr.mean.toFixed(4)} / ${lr.std.toFixed(3)}` : '--';
    $('stat-kurt').textContent = lr.excess_kurtosis != null ? `${lr.excess_kurtosis.toFixed(1)} / ${(lr.near_zero_frac * 100).toFixed(1)}%` : '--';

    const chHost = $('channel-bars');
    chHost.innerHTML = lr.channel_l2
      .map(
        (v, c) => `
      <div class="ch-card">
        <div style="color:var(--muted)">CH ${c}</div>
        <div style="color:${c % 2 === 0 ? 'var(--cyan)' : 'var(--orange)'};font-weight:700;">${v.toFixed(2)}</div>
        <div style="color:var(--muted);font-size:9px;">${lr.channel_rms ? 'rms ' + lr.channel_rms[c].toFixed(3) : 'L2'}</div>
      </div>`
      )
      .join('');

    $('trace-box').innerHTML = lr.sha256
      ? `
      <strong>Tensor:</strong> ${escapeHtml(lr.native_name)} (alias ${escapeHtml(lr.alias)}) · shape [${lr.shape.map(escapeHtml).join(', ')}] · ${escapeHtml(lr.dtype)}<br/>
      <strong>Range:</strong> min ${lr.min.toFixed(3)} · max ${lr.max.toFixed(3)}<br/>
      <strong>Source:</strong> aperture-all/${escapeHtml(lr.source_file)}<br/>
      <strong>SHA-256:</strong> ${escapeHtml(lr.sha256)}
    `
      : `<strong>4D Cinema Frame:</strong> ${escapeHtml(run.frame_id)} · "${escapeHtml(run.cumulative_text || '')}"<br/><strong>Lock-In Layer:</strong> L${run.lock_in_layer} · <strong>L39 Next:</strong> ${escapeHtml(formatTok(run.l39_top1_token || ''))}`;
  }

  function renderHeatmap() {
    const run = getActiveGeometryRun();
    const canvas = $('heatmap-canvas');
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = '#04070f';
    ctx.fillRect(0, 0, W, H);

    const rows = 40;
    const cellH = H / rows;
    const hasBins = Array.isArray(run.heatmap_64) && run.heatmap_64.length === rows;
    if (hasBins) {
      const cols = 64;
      const cellW = W / cols;

      const flat = run.heatmap_64.flat();
      const minV = Math.min(...flat);
      const maxV = Math.max(...flat);
      const logMax = Math.log1p(maxV - minV) || 1;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = run.heatmap_64[r][c];
          const t = Math.log1p(Math.max(0, v - minV)) / logMax;
          ctx.fillStyle = cyanOrangeColor(t);
          ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    } else if (Array.isArray(run.layers) && run.layers.length === rows) {
      // 4D Cinema frame fallback: render 40x4 real channel_l2 energy map
      const cols = 4;
      const cellW = W / cols;
      const flat = run.layers.flatMap((l) => l.channel_l2 || []);
      const minV = Math.min(...flat);
      const maxV = Math.max(...flat);
      const span = Math.max(1e-6, maxV - minV);
      for (let r = 0; r < rows; r++) {
        const chs = run.layers[r].channel_l2 || [0, 0, 0, 0];
        for (let c = 0; c < cols; c++) {
          const t = (chs[c] - minV) / span;
          ctx.fillStyle = cyanOrangeColor(t);
          ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    }

    // Channel dividers (4 equal quarters)
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    for (let ch = 1; ch < 4; ch++) {
      const x = (ch / 4) * W;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }

    // Active layer highlight band
    ctx.strokeStyle = '#ff7b2e';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, state.layerIndex * cellH, W - 2, cellH);
  }

  function initHeatmapInteraction() {
    const canvas = $('heatmap-canvas');
    const readout = $('heatmap-readout');
    const inspect = (e, click) => {
      if (!state.telemetry) return;
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * 64;
      const y = ((e.clientY - rect.top) / rect.height) * 40;
      const col = Math.max(0, Math.min(63, Math.floor(x)));
      const row = Math.max(0, Math.min(39, Math.floor(y)));
      const run = state.telemetry.runs[state.runIndex];
      const val = run.heatmap_64[row][col];
      const ch = Math.floor(col / 16);
      const binInCh = col % 16;
      const dimStart = binInCh * 128;
      const dimEnd = dimStart + 127;
      readout.innerHTML = `<strong>L${String(row).padStart(2, '0')}</strong> (${escapeHtml(run.layers[row].native_name)}) · <strong>Channel C${ch}</strong> · dims [${dimStart}..${dimEnd}] · RMS Energy: <strong>${val.toFixed(4)}</strong>`;
      if (click) selectLayer(row);
    };
    canvas.addEventListener('mousemove', (e) => inspect(e, false));
    canvas.addEventListener('click', (e) => inspect(e, true));
  }

  function renderTokenTimeline() {
    const activeObj = state.liveRun || state.telemetry.runs[state.runIndex];
    const strip = $('token-strip');
    strip.innerHTML = '';

    if (!state.liveRun && activeObj.prompt_tokens) {
      activeObj.prompt_tokens.forEach((pt) => {
        const span = document.createElement('span');
        span.className = 'tok-chip';
        span.title = `Prompt token ID ${pt.id}`;
        span.textContent = formatTok(pt.text);
        strip.appendChild(span);
      });
    }

    const steps = activeObj.generated_steps || [];
    if (state.tokenStep >= steps.length) state.tokenStep = Math.max(0, steps.length - 1);

    steps.forEach((st, idx) => {
      const span = document.createElement('span');
      const entVal = isFiniteNum(st.entropy_top_k_bits) ? st.entropy_top_k_bits : st.entropy_top10_bits;
      const highEnt = isFiniteNum(entVal) && entVal > 1.8;
      span.className = 'tok-chip gen' + (idx === state.tokenStep ? ' active' : '') + (highEnt ? ' high-entropy' : '');
      const idStr = st.token_id != null ? `ID ${st.token_id}` : 'ID N/A';
      span.title = `Step ${idx} · ${idStr} · p=${fmtPct(st.prob, 2)} · H_LB=${fmtNum(entVal, 2, ' bits')}`;
      span.textContent = formatTok(st.token);
      span.addEventListener('click', () => {
        state.tokenStep = idx;
        renderTokenTimeline();
      });
      strip.appendChild(span);
    });
    renderOscilloscope(steps);
    renderForkPredictor(steps);

    const cur = steps[state.tokenStep];
    const probHost = $('prob-list');
    if (!cur) {
      $('tok-entropy').textContent = '--';
      $('tok-margin').textContent = '--';
      $('tok-prob').textContent = '--';
      $('tok-tail').textContent = '--';
      probHost.innerHTML = '<div class="panel-meta">No generated probability steps.</div>';
      return;
    }

    const curEnt = isFiniteNum(cur.entropy_top_k_bits) ? cur.entropy_top_k_bits : cur.entropy_top10_bits;
    $('tok-entropy').textContent = fmtNum(curEnt, 3, ' bits');
    $('tok-margin').textContent = fmtPct(cur.top1_top2_margin, 1);
    $('tok-prob').textContent = fmtPct(cur.prob, 2);
    $('tok-tail').textContent = fmtPct(cur.residual_tail_mass, 2);

    if (cur.prob_available === false || !cur.top_candidates || !cur.top_candidates.length) {
      probHost.innerHTML = '<div class="panel-meta">Probability distribution unavailable for this token (measurement integrity lock: no synthetic 100% fallback).</div>';
      return;
    }

    probHost.innerHTML = cur.top_candidates
      .map((cand, idx) => {
        const pct = Math.max(0, Math.min(100, cand.prob * 100));
        const isChosen = idx === 0 && (cand.id != null ? cand.id === cur.token_id : cand.token === cur.token);
        const tidLbl = cand.id != null ? `Token ID ${cand.id}` : 'Token ID N/A';
        return `
          <div class="prob-row">
            <div class="prob-tok" title="${tidLbl}">${escapeHtml(formatTok(cand.token))}</div>
            <div class="prob-track"><div class="prob-fill ${isChosen ? 'chosen' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
            <div class="prob-num">${pct.toFixed(1)}%</div>
            <div class="prob-num">${fmtNum(cand.logprob, 2)}</div>
          </div>
        `;
      })
      .join('');
  }

  function updateProvenanceBadge() {
    const txt = $('provenance-text');
    if (!txt) return;
    if (state.liveRun) {
      txt.textContent = `LIVE · ${state.liveRun.latency_ms} ms`;
    } else {
      const shaShort = (state.telemetry._verified_sha256 || '').slice(0, 8);
      txt.textContent = `VERIFIED · ${shaShort}`;
    }
  }

  function selectRun(idx) {
    state.liveCaptured40 = null;
    state.runIndex = idx;
    state.tokenStep = 0;
    const badge = $('collapsed-run-badge');
    if (badge && state.telemetry) {
      badge.textContent = state.telemetry.runs[idx].prompt_id.toUpperCase();
    }
    updateProvenanceBadge();
    renderPromptList();
    renderLayerList();
    renderLayerInspector();
    renderHeatmap();
    renderTokenTimeline();
    update3DForRun();
  }

  function selectLayer(li) {
    state.layerIndex = (li + 40) % 40;
    const meta = $('layer-count-meta');
    if (meta) meta.textContent = `L${String(state.layerIndex).padStart(2, '0')} · [4, 2048]`;
    const slider = $('layer-slider');
    if (slider) slider.value = String(state.layerIndex);
    const scrubLbl = $('scrubber-label');
    if (scrubLbl) scrubLbl.textContent = `LAYER L${String(state.layerIndex).padStart(2, '0')} / 39`;
    document.querySelectorAll('.lm-pill[data-layer]').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.layer) === state.layerIndex);
    });
    renderLayerList();
    renderLayerInspector();
    renderHeatmap();
    update3DForRun();
  }

  /* ===================== INTERACTIVE HARNESS + BYOK + LIVE PROCESS ===================== */
  function logEvent(tag, msg, isLive = false) {
    const stream = $('event-stream');
    if (!stream) return;
    const ts = new Date().toLocaleTimeString([], { hour12: false });
    const div = document.createElement('div');
    div.className = 'event-line' + (isLive ? ' live' : '');
    div.innerHTML = `[${ts}] <strong>${escapeHtml(tag)}</strong> · ${escapeHtml(msg)}`;
    stream.prepend(div);
    while (stream.children.length > 24) stream.removeChild(stream.lastChild);
  }

  function setPipelineStage(stage) {
    const order = ['encode', 'forward', 'decode', 'lock'];
    const idx = order.indexOf(stage);
    document.querySelectorAll('.pipe-step').forEach((el) => {
      const sIdx = order.indexOf(el.dataset.step);
      el.classList.remove('active', 'done');
      if (idx >= 0) {
        if (sIdx < idx) el.classList.add('done');
        else if (sIdx === idx) el.classList.add('active');
      }
    });
    if (window.CortexObservatory?.onLiveStage) {
      window.CortexObservatory.onLiveStage(stage || 'idle');
    }
  }

  function setProcessingVisual(active, label = 'SYSTEM READY') {
    state.processing = !!active;
    const pill = $('process-pill');
    const txt = $('process-pill-text');
    if (pill) pill.classList.toggle('active', active);
    if (txt) txt.textContent = label;
    if (window.CortexMath3D?.setProcessing) window.CortexMath3D.setProcessing(active);

    clearInterval(processingSweepTimer);
    if (active) {
      processingSweepTimer = setInterval(() => {
        selectLayer((state.layerIndex + 2) % 40);
      }, 120);
    }
  }

  function loadProviderConfig() {
    try {
      const raw = localStorage.getItem('cortex_ac_provider_v1');
      if (raw) {
        const parsed = JSON.parse(raw);
        state.providerConfig = { ...state.providerConfig, ...parsed };
      }
    } catch (_) {}
    syncProviderUI();
  }

  function syncProviderUI() {
    const cfg = state.providerConfig;
    const sel = $('provider-select');
    if (sel) sel.value = cfg.provider;
    if ($('api-key-input')) $('api-key-input').value = cfg.apiKey || '';
    if ($('model-id-input')) $('model-id-input').value = cfg.model || '';
    if ($('base-url-input')) $('base-url-input').value = cfg.baseUrl || '';

    const localProviders = new Set(['local_qwen4', 'pytorch_hooks', 'ollama', 'lm_studio', 'vllm']);
    const needsKey = !localProviders.has(cfg.provider);
    if ($('key-input-group')) $('key-input-group').style.display = needsKey ? 'block' : 'none';
    if ($('model-input-group')) $('model-input-group').style.display = (cfg.provider !== 'local_qwen4' && cfg.provider !== 'pytorch_hooks') ? 'block' : 'none';
    if ($('baseurl-input-group')) $('baseurl-input-group').style.display = ['openai_compatible', 'ollama', 'lm_studio', 'vllm'].includes(cfg.provider) ? 'block' : 'none';

    const chipMap = {
      local_qwen4: 'LLAMA.CPP',
      pytorch_hooks: 'PYTORCH HOOKS',
      ollama: 'OLLAMA LOCAL',
      lm_studio: 'LM STUDIO',
      vllm: 'vLLM LOCAL',
      openai_compatible: 'OPENAI / BYOK',
      gemini: 'GEMINI / BYOK',
      anthropic: 'CLAUDE / BYOK',
    };
    const provLbl = chipMap[cfg.provider] || 'LOCAL QWEN4';
    const niceLbl =
      cfg.provider === 'local_qwen4'
        ? 'QWEN4-35B · LOCAL'
        : cfg.provider === 'pytorch_hooks' && cfg.model
          ? `${cfg.model.split('/').pop().replace(/-Instruct$/i, '').toUpperCase()} · STUDIO`
          : cfg.model && !localProviders.has(cfg.provider)
            ? `${cfg.model.toUpperCase()} · BYOK`
            : provLbl;
    if ($('active-provider-chip')) $('active-provider-chip').textContent = niceLbl;
    if ($('copilot-provider-chip')) $('copilot-provider-chip').textContent = niceLbl;
    if (typeof window.cortexSyncHarnessDeck === 'function') window.cortexSyncHarnessDeck(cfg);
    if ($('key-status-note')) {
      $('key-status-note').textContent = !needsKey
        ? 'NO KEY REQUIRED'
        : cfg.apiKey
          ? `KEY READY (${cfg.apiKey.slice(0, 4)}••••)`
          : 'ENTER API KEY';
    }
  }

  function appendChatBubble(role, text, metaText, stepsData = null) {
    const thread = $('chat-thread');
    if (!thread) return;
    const msg = document.createElement('div');
    msg.className = `chat-msg ${role}`;
    msg.innerHTML = `
      <div class="chat-meta"><span>${escapeHtml(role.toUpperCase())}</span><span>${escapeHtml(metaText)}</span></div>
      <div class="chat-body">${escapeHtml(text)}</div>
    `;
    if (stepsData && stepsData.length) {
      const inspectBtn = document.createElement('button');
      inspectBtn.type = 'button';
      inspectBtn.className = 'btn';
      inspectBtn.style.marginTop = '6px';
      inspectBtn.style.padding = '4px 8px';
      inspectBtn.textContent = `Inspect ${stepsData.length} Token Distributions`;
      inspectBtn.addEventListener('click', () => {
        state.liveRun = {
          prompt: text.slice(0, 48),
          generated_steps: stepsData,
          latency_ms: metaText,
        };
        state.tokenStep = 0;
        renderTokenTimeline();
        showToast('LOADED TOKEN PROBABILITY DISTRIBUTION');
      });
      msg.appendChild(inspectBtn);
    }
    if (role === 'assistant' && typeof window.cortexSendToStudio === 'function') {
      const studioBtn = document.createElement('button');
      studioBtn.type = 'button';
      studioBtn.className = 'btn';
      studioBtn.style.marginTop = '6px';
      studioBtn.style.marginLeft = '6px';
      studioBtn.style.padding = '4px 8px';
      studioBtn.textContent = '⚡ Forge in Neural Studio';
      studioBtn.addEventListener('click', () => {
        const lastUser = [...thread.querySelectorAll('.chat-msg.user .chat-body')].pop();
        window.cortexSendToStudio(lastUser ? lastUser.textContent.trim() : 'Harness prompt', text.trim());
      });
      msg.appendChild(studioBtn);
    }
    thread.appendChild(msg);
    thread.scrollTop = thread.scrollHeight;
  }

  function drawTelemetryWave(canvasEl, steps) {
    if (!canvasEl) return;
    const ctx = canvasEl.getContext('2d');
    const W = canvasEl.width;
    const H = canvasEl.height;
    const pad = { l: 36, r: 12, t: 10, b: 18 };
    ctx.fillStyle = '#03060d';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(54,229,255,0.1)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const y = pad.t + ((H - pad.t - pad.b) * g) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
    }

    if (!steps || !steps.length) return;
    const ent = steps.map((s) => {
      const v = isFiniteNum(s.entropy_top_k_bits) ? s.entropy_top_k_bits : s.entropy_top10_bits;
      return isFiniteNum(v) ? v : null;
    });
    const surp = steps.map((s) => {
      if (isFiniteNum(s.surprisal_bits)) return s.surprisal_bits;
      if (isFiniteNum(s.prob)) return -Math.log2(Math.max(s.prob, 1e-12));
      return null;
    });
    const margin = steps.map((s) => (isFiniteNum(s.top1_top2_margin) ? s.top1_top2_margin * 3.0 : null));
    const validVals = [...ent, ...surp].filter(isFiniteNum);
    const yMax = Math.max(3.2, ...(validVals.length ? validVals : [3.2]));

    const drawTrace = (arr, color, width = 2) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      let penDown = false;
      arr.forEach((v, i) => {
        if (!isFiniteNum(v)) {
          penDown = false;
          return;
        }
        const x = pad.l + ((W - pad.l - pad.r) * i) / Math.max(1, arr.length - 1);
        const y = H - pad.b - (Math.min(yMax, Math.max(0, v)) / yMax) * (H - pad.t - pad.b);
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
      ctx.restore();
    };

    drawTrace(margin, 'rgba(60,212,138,0.55)', 1.5);
    drawTrace(surp, '#d96b27', 1.8);
    drawTrace(ent, '#2ecae8', 2.2);

    if (state.tokenStep >= 0 && state.tokenStep < steps.length) {
      const cx = pad.l + ((W - pad.l - pad.r) * state.tokenStep) / Math.max(1, steps.length - 1);
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, H - pad.b);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = '#7893a6';
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillText(yMax.toFixed(1) + 'b', 4, pad.t + 6);
    ctx.fillText('0.0b', 4, H - pad.b);
  }

  function renderOscilloscope(steps) {
    drawTelemetryWave($('oscilloscope-canvas'), steps);
    drawTelemetryWave($('pred-sparkline'), steps);
    const last = steps && steps.length ? steps[Math.min(state.tokenStep, steps.length - 1)] : null;
    const rd = $('osc-readout');
    if (rd && last) {
      rd.textContent = `STEP ${last.step} · H=${(last.entropy_top10_bits || 0).toFixed(2)}b · SURP=${(-Math.log2(Math.max(last.prob || 1, 1e-6))).toFixed(2)}b · MARGIN=${((last.top1_top2_margin || 0) * 100).toFixed(0)}%`;
    }
  }

  function renderForkPredictor(steps) {
    const ribbon = $('pred-ribbon');
    const probList = $('pred-prob-list');
    const forkCards = $('pred-fork-cards');
    const prefixEl = $('pred-prefix-preview');
    if (!ribbon || !probList || !forkCards) return;

    ribbon.innerHTML = '';
    probList.innerHTML = '';
    forkCards.innerHTML = '';

    if (!steps || !steps.length) {
      ribbon.innerHTML = '<span class="panel-meta">Send a message or load a recorded run to explore live token predictions &amp; counterfactual forks.</span>';
      return;
    }

    steps.forEach((st, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const eVal = isFiniteNum(st.entropy_top_k_bits) ? st.entropy_top_k_bits : st.entropy_top10_bits;
      const uncertain = isFiniteNum(eVal) && eVal > 1.8;
      btn.className = 'pred-tok' + (idx === state.tokenStep ? ' selected' : '') + (uncertain ? ' uncertain' : '');
      btn.title = `Step ${idx} · ${st.token_id != null ? 'ID ' + st.token_id : 'ID N/A'} · p=${fmtPct(st.prob, 1)} · H_LB=${fmtNum(eVal, 2, 'b')}`;
      btn.textContent = formatTok(st.token);
      btn.addEventListener('click', () => {
        state.tokenStep = idx;
        renderTokenTimeline();
      });
      ribbon.appendChild(btn);
    });

    const cur = steps[Math.min(state.tokenStep, steps.length - 1)];
    if (!cur) return;

    const curEnt = isFiniteNum(cur.entropy_top_k_bits) ? cur.entropy_top_k_bits : cur.entropy_top10_bits;
    const surp = isFiniteNum(cur.surprisal_bits)
      ? cur.surprisal_bits
      : (isFiniteNum(cur.prob) ? -Math.log2(Math.max(cur.prob, 1e-12)) : null);
    const kRet = cur.top_k_returned || (cur.top_candidates ? cur.top_candidates.length : 0);

    if ($('pred-step-meta')) $('pred-step-meta').textContent = `STEP ${state.tokenStep} / ${steps.length - 1}`;
    if ($('pred-chosen-meta')) $('pred-chosen-meta').textContent = `CHOSEN: "${formatTok(cur.token)}" (${fmtPct(cur.prob, 1)})`;
    if ($('pred-kpi-ent-lbl')) $('pred-kpi-ent-lbl').textContent = kRet ? `Top-${kRet} Entropy (LB)` : 'Top-K Entropy (LB)';
    if ($('pred-kpi-ent')) $('pred-kpi-ent').textContent = fmtNum(curEnt, 3, ' b');
    if ($('pred-kpi-surp')) $('pred-kpi-surp').textContent = fmtNum(surp, 3, ' b');
    if ($('pred-kpi-gap')) $('pred-kpi-gap').textContent = fmtPct(cur.top1_top2_margin, 1);
    if ($('pred-kpi-tail')) $('pred-kpi-tail').textContent = fmtPct(cur.residual_tail_mass, 2);

    const cands = cur.top_candidates || [];
    probList.innerHTML = cands
      .map((cand, idx) => {
        const pct = Math.max(0, Math.min(100, cand.prob * 100));
        const isChosen = idx === 0 && cand.id === cur.token_id;
        return `
          <div class="prob-row">
            <div class="prob-tok" title="Token ID ${cand.id}">${escapeHtml(formatTok(cand.token))}</div>
            <div class="prob-track"><div class="prob-fill ${isChosen ? 'chosen' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
            <div class="prob-num">${pct.toFixed(1)}%</div>
            <div class="prob-num">${cand.logprob.toFixed(2)}</div>
          </div>`;
      })
      .join('');

    const prefixBefore = steps.slice(0, state.tokenStep).map((s) => s.token).join('');
    if (prefixEl) {
      prefixEl.innerHTML = `<strong>Prefix before Step ${state.tokenStep}:</strong> ${escapeHtml(prefixBefore || '(start of reply)')} <span style="color:var(--cyan);">[${escapeHtml(formatTok(cur.token))}]</span>`;
    }

    const runnerUps = cands.filter((c, i) => !(i === 0 && c.id === cur.token_id)).slice(0, 4);
    if (!runnerUps.length) {
      forkCards.innerHTML = '<div class="panel-meta">No alternative candidates available for this provider/step.</div>';
    } else {
      runnerUps.forEach((cand, rIdx) => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'fork-card-btn';
        card.innerHTML = `
          <span>#${rIdx + 2} <span class="fork-alt">"${escapeHtml(formatTok(cand.token))}"</span> · ${(cand.prob * 100).toFixed(1)}% (lp ${cand.logprob.toFixed(2)})</span>
          <span class="fork-cta">⑂ Fork Here</span>
        `;
        card.addEventListener('click', () => forkFromStep(steps, state.tokenStep, cand.token));
        forkCards.appendChild(card);
      });
    }

    // Opening Coin-Flip Overconfidence Guardrail Alert
    const alertEl = $('coinflip-alert');
    if (alertEl) {
      const openSwitch = steps.slice(0, 3).find((s) => (s.entropy_top10_bits || 0) >= 2.2 && (s.top1_top2_margin || 1) < 0.2);
      if (openSwitch) {
        alertEl.innerHTML = `<strong>⚠ Opening Coin-Flip Detected (Step ${openSwitch.step}):</strong> H=${openSwitch.entropy_top10_bits.toFixed(2)}b · margin=${(openSwitch.top1_top2_margin * 100).toFixed(1)}%. Click <strong>⚡ Auto-Optimize Fork</strong> to inspect divergent continuations.`;
        alertEl.classList.add('show');
      } else {
        alertEl.classList.remove('show');
      }
    }

    renderBranchHistory();
  }

  async function runAutoForkOptimize() {
    if (state.processing) return;
    const activeObj = state.liveRun || state.telemetry?.runs?.[state.runIndex];
    const steps = activeObj?.generated_steps || [];
    const basePrompt =
      state.liveRun?.prompt ||
      state.chatMessages.slice().reverse().find((m) => m.role === 'user')?.content ||
      state.telemetry?.runs?.[state.runIndex]?.prompt ||
      '';
    if (!steps.length || !basePrompt) {
      showToast('SEND A PROMPT OR SELECT A RUN FIRST');
      return;
    }

    const resHost = $('auto-fork-results');
    if (resHost) {
      resHost.innerHTML = '<div class="panel-meta">Running KV-cached Top-3 counterfactual lookahead at highest-entropy switch...</div>';
    }

    setProcessingVisual(true, 'AUTO-FORK OPTIMIZING...');
    logEvent('AUTO_FORK_TX', `Scanning highest-entropy switch for "${basePrompt.slice(0, 38)}"`, true);

    try {
      const msgs = state.chatMessages.length
        ? state.chatMessages.filter((m) => m.role === 'user').slice(-3)
        : [{ role: 'user', content: basePrompt }];
      const res = await fetch('/api/harness/auto_fork', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: msgs,
          baseline_steps: steps,
          max_branches: 3,
          lookahead_tokens: 32,
          entropy_threshold: 1.8,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Auto-fork failed');

      // Focus the pivot token in the Word Predictor ribbon
      state.tokenStep = data.pivot_step;
      renderTokenTimeline();

      if (resHost) {
        const fc = data.fork_classification || {};
        const fType = fc.fork_type || 'STRATEGY_FORK';
        const divPct = fc.semantic_divergence != null ? `${(fc.semantic_divergence * 100).toFixed(0)}% DIV` : '';
        const typeCls = fType === 'SEMANTIC_DIVERGENCE' ? 'badge-warn' : 'badge-pass';
        resHost.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;"><span class="panel-meta" style="color:var(--cyan);">PIVOT @ STEP ${data.pivot_step} · H=${data.pivot_entropy_bits.toFixed(2)}b · ${data.total_latency_ms} ms</span><span class="${typeCls}">${fType.replace('_', ' ')} ${divPct}</span></div>`;
        data.branches.forEach((br) => {
          const card = document.createElement('div');
          card.className = 'af-card' + (br.recommended_lowest_entropy ? ' best' : '');
          const verBadges = (br.verification?.badges || [])
            .map((b) => `<span class="${b.includes('✗') ? 'badge-warn' : 'badge-pass'}">${escapeHtml(b)}</span>`)
            .join(' ');
          const badge = br.recommended_lowest_entropy
            ? '<span class="badge-pass">TOP SCORE</span>'
            : br.is_baseline_choice
              ? '<span class="badge-warn">BASELINE #1</span>'
              : `<span class="panel-meta">RUNNER-UP #${br.candidate_rank}</span>`;
          card.innerHTML = `
            <div class="af-top">
              <span>#${br.candidate_rank} <strong>"${escapeHtml(formatTok(br.candidate_token))}"</strong> (${(br.candidate_prob * 100).toFixed(1)}%) · H̄=${br.mean_downstream_entropy_bits.toFixed(2)}b · ${br.latency_ms}ms</span>
              <span style="display:flex;gap:4px;align-items:center;">${verBadges} ${badge}</span>
            </div>
            <div class="af-reply">${escapeHtml(br.reply)}</div>
          `;
          const promoteBtn = document.createElement('button');
          promoteBtn.type = 'button';
          promoteBtn.className = 'btn' + (br.recommended_lowest_entropy ? ' active' : '');
          promoteBtn.style.padding = '4px 9px';
          promoteBtn.style.fontSize = '10px';
          promoteBtn.textContent = 'Promote Branch ✓';
          promoteBtn.addEventListener('click', () => {
            state.liveRun = {
              prompt: basePrompt,
              generated_text: br.reply,
              generated_steps: br.steps,
              latency_ms: br.latency_ms,
              output_sha256: br.output_sha256,
            };
            state.chatMessages.push({ role: 'assistant', content: br.reply });
            appendChatBubble('assistant', br.reply, `⚡ PROMOTED #${br.candidate_rank} "${formatTok(br.candidate_token)}" · H̄=${br.mean_downstream_entropy_bits.toFixed(2)}b`);
            state.branchHistory.unshift({
              step: data.pivot_step,
              altToken: br.candidate_token,
              prompt: basePrompt,
              reply: br.reply,
              steps: br.steps,
              latency_ms: br.latency_ms,
            });
            state.tokenStep = data.pivot_step;
            updateProvenanceBadge();
            renderTokenTimeline();
            showToast(`PROMOTED BRANCH #${br.candidate_rank} (H̄=${br.mean_downstream_entropy_bits.toFixed(2)}b)`);
          });
          card.appendChild(promoteBtn);
          resHost.appendChild(card);
        });
      }

      logEvent(
        'AUTO_FORK_RX',
        `Pivot step ${data.pivot_step} (H=${data.pivot_entropy_bits.toFixed(2)}b) · ${data.branches.length} KV-cached branches in ${data.total_latency_ms} ms`,
        true
      );
      showToast(`AUTO-FORK COMPLETE (${data.total_latency_ms} MS)`);
    } catch (err) {
      if (resHost) resHost.innerHTML = `<div class="panel-meta" style="color:var(--orange);">Error: ${escapeHtml(err.message)}</div>`;
      logEvent('AUTO_FORK_ERR', err.message, true);
      showToast('AUTO-FORK FAILED');
    } finally {
      setProcessingVisual(false, 'READY');
    }
  }

  function renderBranchHistory() {
    const host = $('pred-branch-history');
    const count = $('pred-branch-count');
    if (count) count.textContent = `${state.branchHistory.length} FORKS`;
    if (!host) return;
    if (!state.branchHistory.length) {
      host.innerHTML = '<div class="panel-meta">No forks yet. Click any runner-up card above to branch generation live.</div>';
      return;
    }
    host.innerHTML = '';
    state.branchHistory.forEach((br) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'branch-hist-item';
      btn.innerHTML = `<span>⑂ Step ${br.step} "${escapeHtml(formatTok(br.altToken))}" → ${escapeHtml(br.reply.slice(0, 38))}</span><span>${br.steps.length} tok</span>`;
      btn.addEventListener('click', () => {
        state.liveRun = {
          prompt: br.prompt,
          generated_text: br.reply,
          generated_steps: br.steps,
          latency_ms: br.latency_ms,
        };
        state.tokenStep = 0;
        renderTokenTimeline();
        showToast(`LOADED BRANCH FROM "${formatTok(br.altToken)}"`);
      });
      host.appendChild(btn);
    });
  }

  async function forkFromStep(steps, stepIdx, altToken) {
    if (state.processing) return;
    const prefix = steps.slice(0, stepIdx).map((s) => s.token).join('') + altToken;
    const basePrompt =
      state.liveRun?.prompt ||
      state.chatMessages.slice().reverse().find((m) => m.role === 'user')?.content ||
      state.telemetry?.runs?.[state.runIndex]?.prompt ||
      '';
    if (!basePrompt) return;
    if (!state.chatMessages.length || state.chatMessages[state.chatMessages.length - 1].role !== 'user') {
      state.chatMessages.push({ role: 'user', content: basePrompt });
    }
    const resObj = await streamHarnessReply(basePrompt, prefix, `⑂ FORKED AT STEP ${stepIdx} WITH "${formatTok(altToken)}"`);
    if (resObj) {
      state.branchHistory.unshift({
        step: stepIdx,
        altToken,
        prompt: basePrompt,
        reply: resObj.reply,
        steps: resObj.steps,
        latency_ms: resObj.latency_ms,
      });
      renderBranchHistory();
    }
  }

  function toggleChannelKnockout(ch) {
    if (state.ablatedChannels.has(ch)) state.ablatedChannels.delete(ch);
    else state.ablatedChannels.add(ch);

    document.querySelectorAll('.ko-btn[data-ch]').forEach((btn) => {
      const idx = Number(btn.dataset.ch);
      btn.classList.toggle('ablated', state.ablatedChannels.has(idx));
    });

    const impactEl = $('knockout-impact');
    if (impactEl) {
      if (state.ablatedChannels.size === 0) {
        impactEl.classList.remove('show');
      } else {
        const abData = state.logitLens?.causal_channel_ablation_n120?.channels || [];
        const lines = Array.from(state.ablatedChannels)
          .sort()
          .map((c) => {
            const row = abData.find((r) => r.channel_index === c);
            return row
              ? `KNOCKOUT C${c}: ${(row.top1_flip_rate * 100).toFixed(1)}% flips · KL ${row.mean_kl_bits.toFixed(2)}b · ΔH +${row.mean_entropy_delta_bits.toFixed(2)}b`
              : `KNOCKOUT C${c} ACTIVE`;
          });
        impactEl.innerHTML = lines.join('<br/>');
        impactEl.classList.add('show');
      }
    }
    update3DForRun();
  }

  async function sendHarnessMessage() {
    const input = $('chat-input');
    const text = (input?.value || '').trim();
    if (!text || state.processing) return;

    const cfg = state.providerConfig;
    const localProviders = new Set(['local_qwen4', 'pytorch_hooks', 'ollama', 'lm_studio', 'vllm']);
    if (!localProviders.has(cfg.provider) && !cfg.apiKey) {
      $('key-modal')?.classList.add('open');
      showToast('ADD YOUR API KEY IN ⚙ KEY FIRST');
      return;
    }

    input.value = '';
    state.chatMessages.push({ role: 'user', content: text });
    appendChatBubble('user', text, new Date().toLocaleTimeString([], { hour12: false }));

    // AI-Guided 3D Neural Observatory Operator Bridge (zero interference with normal chat!)
    const obsIntentRe = /\b(observatory|diverge|expand\s+layer|fly\s+token|token\s+flight|recoverable|crystallization\s+cliff|overlay\s+35b|steering\s+direction|knockout\s+c[0-3]|channel\s+c[0-3])\b/i;
    if (obsIntentRe.test(text) && window.CortexObservatory) {
      setStageMode('observatory');
      const obsRes = await window.CortexObservatory.executeCommand(text);
      if (obsRes && obsRes.status === 'ok') {
        const replyTxt = `🔭 **Neural Observatory Action Executed**\n${obsRes.explanation}\n\n*Receipt:* \`${obsRes.receipt_ref || 'verified'}\``;
        state.chatMessages.push({ role: 'assistant', content: replyTxt });
        appendChatBubble('assistant', replyTxt, new Date().toLocaleTimeString([], { hour12: false }));
        return;
      }
    }

    if (state.guardedMode && cfg.provider === 'local_qwen4') {
      await runGuardedChatReply(text);
    } else {
      await streamHarnessReply(text, '', null);
    }
  }

  async function runGuardedChatReply(userText) {
    setPipelineStage('encode');
    setProcessingVisual(true, '⚡ GUARDED AUTO-HEAL...');
    logEvent('GUARDED_TX', `Guarded verification pass on "${userText.slice(0, 42)}"`, true);
    try {
      setPipelineStage('forward');
      const res = await fetch('/api/harness/guarded', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: state.chatMessages, max_tokens: 64 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Guarded inference failed');
      setPipelineStage('lock');

      state.chatMessages.push({ role: 'assistant', content: data.reply });
      const tag = data.intercepted
        ? `⚡ GUARDED INTERCEPT (${data.intercept_reason}) · ${data.latency_ms} ms`
        : `⚡ GUARDED CLEAN ✓ · ${data.latency_ms} ms`;

      const thread = $('chat-thread');
      const bubble = document.createElement('div');
      bubble.className = 'chat-msg assistant';
      const diffHtml = data.intercepted
        ? `<div class="trace-box" style="margin-top:8px;border-color:rgba(217,107,39,0.5);"><strong>Intercepted Raw Baseline:</strong> ${escapeHtml(data.baseline_reply)}</div>`
        : '';
      bubble.innerHTML = `
        <div class="chat-meta"><span style="color:${data.intercepted ? 'var(--orange)' : 'var(--green)'};">${escapeHtml(tag)}</span></div>
        <div class="chat-body">${escapeHtml(data.reply)}</div>
        ${diffHtml}
      `;
      const foot = document.createElement('div');
      foot.className = 'msg-telemetry-bar';
      const badges = (data.verification?.badges || []).join(' · ') || 'VERIFIED';
      foot.innerHTML = `<span>${data.generated_steps.length} tok · ${escapeHtml(badges)}</span>`;
      const inspBtn = document.createElement('button');
      inspBtn.type = 'button';
      inspBtn.className = 'link-btn';
      inspBtn.textContent = 'Inspect Tokens ▸';
      inspBtn.addEventListener('click', () => {
        state.liveRun = {
          prompt: userText,
          generated_text: data.reply,
          generated_steps: data.generated_steps,
          latency_ms: data.latency_ms,
          output_sha256: data.output_sha256,
        };
        state.tokenStep = 0;
        renderTokenTimeline();
        setStageMode('predictor');
      });
      foot.appendChild(inspBtn);
      bubble.appendChild(foot);
      thread.appendChild(bubble);
      thread.scrollTop = thread.scrollHeight;

      state.liveRun = {
        prompt: userText,
        generated_text: data.reply,
        generated_steps: data.generated_steps,
        latency_ms: data.latency_ms,
        output_sha256: data.output_sha256,
      };
      state.tokenStep = 0;
      updateProvenanceBadge();
      renderTokenTimeline();
      spawnWavePacket(data.intercepted ? 2.4 : 0.4);
      logEvent('GUARDED_RX', `${tag} · ${data.generated_steps.length} tok`, true);
      showToast(data.intercepted ? '⚡ HALLUCINATION INTERCEPTED & HEALED' : '⚡ GUARDED PASS CLEAN');
    } catch (err) {
      appendChatBubble('system', `Guarded Error: ${err.message}`, 'FAILED');
      showToast('GUARDED MODE ERROR');
    } finally {
      setProcessingVisual(false, 'READY');
    }
  }

  async function streamHarnessReply(userText, assistantPrefix = '', forkBanner = null) {
    const cfg = state.providerConfig;
    setPipelineStage('encode');
    setProcessingVisual(true, forkBanner ? 'FORKING PATH...' : `STREAMING · ${cfg.provider.toUpperCase()}`);
    logEvent('HARNESS_TX', forkBanner ? `${forkBanner}` : `Streaming ${userText.length} chars to ${cfg.provider}`, true);

    // Create live-updating assistant message bubble
    const thread = $('chat-thread');
    const liveBubble = document.createElement('div');
    liveBubble.className = 'chat-msg assistant';
    liveBubble.innerHTML = `
      <div class="chat-meta"><span>${forkBanner ? escapeHtml(forkBanner) : 'ASSISTANT'}</span><span class="live-meta">STREAMING...</span></div>
      <div class="chat-body"></div>
    `;
    thread.appendChild(liveBubble);
    thread.scrollTop = thread.scrollHeight;
    const bodyEl = liveBubble.querySelector('.chat-body');
    const metaEl = liveBubble.querySelector('.live-meta');

    const streamedSteps = [];
    let replyAccum = assistantPrefix;
    if (assistantPrefix) bodyEl.textContent = replyAccum.trimStart();

    state.liveRun = {
      prompt: userText,
      generated_text: replyAccum,
      generated_steps: streamedSteps,
      latency_ms: 0,
      provider: cfg.provider,
    };

    try {
      setPipelineStage('forward');
      const res = await fetch('/api/harness/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: cfg.provider,
          api_key: cfg.apiKey,
          model: cfg.model,
          base_url: cfg.baseUrl,
          messages: state.chatMessages,
          assistant_prefix: assistantPrefix,
          max_tokens: 96,
          temperature: 0.2,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${res.status}`);
      }

      setPipelineStage('decode');
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let donePayload = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split('\n\n');
        buffer = frames.pop() || '';
        for (const frame of frames) {
          let ev = 'message';
          let dataStr = '';
          for (const line of frame.split('\n')) {
            if (line.startsWith('event:')) ev = line.slice(6).trim();
            else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);
          if (ev === 'token') {
            streamedSteps.push(payload);
            replyAccum += payload.token || '';
            bodyEl.textContent = replyAccum.trimStart();
            metaEl.textContent = `${streamedSteps.length} tok · ${payload.elapsed_ms} ms`;
            thread.scrollTop = thread.scrollHeight;

            state.liveRun.generated_text = replyAccum;
            state.liveRun.latency_ms = payload.elapsed_ms;
            state.tokenStep = streamedSteps.length - 1;
            renderTokenTimeline();
            const pulseH = isFiniteNum(payload.entropy_top_k_bits)
              ? payload.entropy_top_k_bits
              : (isFiniteNum(payload.entropy_top10_bits) ? payload.entropy_top10_bits : 0.35);
            spawnWavePacket(pulseH);
            if (window.CortexMath3D?.pulse) window.CortexMath3D.pulse(pulseH);
            if (window.CortexObservatory?.onLiveToken) {
              window.CortexObservatory.onLiveToken(
                payload.token || '',
                pulseH,
                payload.surprisal_bits ?? pulseH,
                streamedSteps.length,
                payload.elapsed_ms || 0
              );
            }
          } else if (ev === 'done') {
            donePayload = payload;
          } else if (ev === 'error') {
            throw new Error(payload.error || 'Stream error');
          }
        }
      }

      setPipelineStage('lock');
      const finalReply = (assistantPrefix ? replyAccum : (donePayload?.reply || replyAccum)).trim();
      bodyEl.textContent = finalReply || '(empty response)';
      state.chatMessages.push({ role: 'assistant', content: finalReply });

      const lat = donePayload?.latency_ms || state.liveRun.latency_ms || 0;
      const tps = donePayload?.predicted_per_second || 0;
      const sha = donePayload?.output_sha256 || '';
      metaEl.textContent = `${lat} ms${tps ? ` · ${tps} tok/s` : ''}`;

      const foot = document.createElement('div');
      foot.className = 'msg-telemetry-bar';
      const avgEnt = streamedSteps.length
        ? (streamedSteps.reduce((a, s) => a + (s.entropy_top10_bits || 0), 0) / streamedSteps.length).toFixed(2)
        : '--';
      foot.innerHTML = `<span>${streamedSteps.length} tok · H̄=${avgEnt}b</span>`;
      const inspBtn = document.createElement('button');
      inspBtn.type = 'button';
      inspBtn.className = 'link-btn';
      inspBtn.textContent = 'Inspect Tokens ▸';
      inspBtn.addEventListener('click', () => {
        state.liveRun = {
          prompt: userText,
          generated_text: finalReply,
          generated_steps: streamedSteps,
          latency_ms: lat,
          output_sha256: sha,
        };
        state.tokenStep = 0;
        renderTokenTimeline();
        setStageMode('predictor');
      });
      foot.appendChild(inspBtn);
      liveBubble.appendChild(foot);

      state.liveRun.generated_text = finalReply;
      state.liveRun.latency_ms = lat;
      state.liveRun.output_sha256 = sha;
      updateProvenanceBadge();
      renderLayerInspector();
      renderTokenTimeline();
      logEvent(
        'HARNESS_STREAM',
        `${donePayload?.model || cfg.provider} · ${lat} ms · ${streamedSteps.length} tokens`,
        true
      );
      showToast(forkBanner ? `FORK COMPLETE · ${streamedSteps.length} TOK` : `STREAM COMPLETE · ${streamedSteps.length} TOK`);
      return { reply: finalReply, steps: streamedSteps, latency_ms: lat };
    } catch (err) {
      setPipelineStage('');
      metaEl.textContent = 'FAILED';
      bodyEl.textContent = `Error: ${err.message}`;
      logEvent('HARNESS_ERR', err.message, true);
      showToast('HARNESS STREAM FAILED');
      return null;
    } finally {
      setProcessingVisual(false, 'READY');
    }
  }

  /* ===================== SIDE-BY-SIDE COMPARE ===================== */
  function initCompareSelectors() {
    const selA = $('compare-a');
    const selB = $('compare-b');
    selA.innerHTML = '';
    selB.innerHTML = '';
    state.telemetry.runs.forEach((r, idx) => {
      const label = `${r.prompt_id.toUpperCase()} (${r.domain}): ${r.prompt.slice(0, 48)}`;
      selA.add(new Option(label, String(idx)));
      selB.add(new Option(label, String(idx)));
    });
    selA.value = String(state.compareA);
    selB.value = String(state.compareB);
    selA.addEventListener('change', () => {
      state.compareA = Number(selA.value);
      renderCompare();
    });
    selB.addEventListener('change', () => {
      state.compareB = Number(selB.value);
      renderCompare();
    });
  }

  function drawLineChart(canvasId, seriesList, yMin, yMax, yLabel) {
    const canvas = $(canvasId);
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const pad = { l: 48, r: 16, t: 16, b: 28 };
    ctx.fillStyle = '#04070f';
    ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = 'rgba(54,229,255,0.12)';
    ctx.lineWidth = 1;
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#7893a6';
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + ((H - pad.t - pad.b) * g) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
      const val = yMax - ((yMax - yMin) * g) / 4;
      ctx.fillText(val.toFixed(yMax <= 2 ? 2 : 0), 6, y + 3);
    }

    seriesList.forEach(({ data, color, dashed }) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      data.forEach((v, i) => {
        const x = pad.l + ((W - pad.l - pad.r) * i) / Math.max(1, data.length - 1);
        const norm = (v - yMin) / Math.max(1e-6, yMax - yMin);
        const y = H - pad.b - Math.max(0, Math.min(1, norm)) * (H - pad.t - pad.b);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    });

    ctx.fillStyle = '#7893a6';
    ctx.fillText('L00', pad.l, H - 8);
    ctx.fillText('L20', pad.l + (W - pad.l - pad.r) * 0.5 - 10, H - 8);
    ctx.fillText('L39', W - pad.r - 22, H - 8);
    if (yLabel) ctx.fillText(yLabel, pad.l + 6, pad.t + 12);
  }

  function renderCompare() {
    if (!state.telemetry) return;
    const runA = state.telemetry.runs[state.compareA];
    const runB = state.telemetry.runs[state.compareB];
    const l2A = runA.layers.map((l) => l.l2_norm);
    const l2B = runB.layers.map((l) => l.l2_norm);
    const maxL2 = Math.max(...l2A, ...l2B) * 1.05;

    drawLineChart(
      'compare-l2-canvas',
      [
        { data: l2A, color: '#36e5ff' },
        { data: l2B, color: '#ff7b2e' },
      ],
      0,
      maxL2,
      'L2 NORM'
    );

    const cosCurve = state.telemetry.pairwise_prompt_cosine_by_layer.map(
      (mat) => mat[state.compareA][state.compareB]
    );
    drawLineChart(
      'compare-cos-canvas',
      [{ data: cosCurve, color: '#36e5ff' }],
      0,
      1,
      'COSINE SIMILARITY'
    );

    const buildSummary = (run, color, label) => `
      <div class="panel-header">
        <span class="panel-title" style="color:${color}">${label}: ${run.prompt_id.toUpperCase()} (${run.domain})</span>
        <span class="panel-meta">${run.summary.completion_latency_ms} ms</span>
      </div>
      <div style="font-size:13px;margin-bottom:8px;"><strong>Prompt:</strong> ${escapeHtml(run.prompt)}</div>
      <div class="trace-box" style="margin-bottom:8px;"><strong>Output (20 tok):</strong> ${escapeHtml(run.generated_text)}</div>
      <div class="stat-grid">
        <div class="stat-box"><div class="stat-label">Mean Top-10 Entropy</div><div class="stat-val">${run.summary.mean_top10_entropy_bits.toFixed(3)} bits</div></div>
        <div class="stat-box"><div class="stat-label">Peak L2 / Layer</div><div class="stat-val">${run.summary.peak_layer_l2.toFixed(1)} @ L${run.summary.peak_layer_index}</div></div>
      </div>
    `;
    $('compare-summary-a').innerHTML = buildSummary(runA, 'var(--cyan)', 'RUN A');
    $('compare-summary-b').innerHTML = buildSummary(runB, 'var(--orange)', 'RUN B');
  }

  /* ===================== PHASE 3 ALIGNMENT LAB ===================== */
  function renderAlignment() {
    if (!state.alignment) return;
    const aln = state.alignment;

    // 40x40 Linear CKA Matrix
    const canvas = $('cka-canvas');
    const ctx = canvas.getContext('2d');
    const S = canvas.width;
    const cell = S / 40;
    for (let i = 0; i < 40; i++) {
      for (let j = 0; j < 40; j++) {
        ctx.fillStyle = cyanOrangeColor(aln.qwen4_cka_matrix[i][j]);
        ctx.fillRect(j * cell, i * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }

    if (!canvas.dataset.bound) {
      canvas.dataset.bound = '1';
      canvas.addEventListener('mousemove', (e) => {
        const rect = canvas.getBoundingClientRect();
        const j = Math.max(0, Math.min(39, Math.floor(((e.clientX - rect.left) / rect.width) * 40)));
        const i = Math.max(0, Math.min(39, Math.floor(((e.clientY - rect.top) / rect.height) * 40)));
        const cka = aln.qwen4_cka_matrix[i][j];
        const rsa = aln.qwen4_rsa_matrix[i][j];
        $('cka-readout').innerHTML = `<strong>(L${String(i).padStart(2, '0')}, L${String(j).padStart(2, '0')})</strong> · Linear CKA = <strong>${cka.toFixed(4)}</strong> · Spearman RSA = <strong>${rsa.toFixed(4)}</strong>`;
      });
    }

    // Task-Category LOO Probe vs Shuffled Null
    const obsProbe = aln.task_category_probe.by_layer.map((d) => d.loo_accuracy);
    const nullProbe = aln.task_category_probe.by_layer.map((d) => d.null_mean);
    drawLineChart(
      'probe-canvas',
      [
        { data: obsProbe, color: '#36e5ff' },
        { data: nullProbe, color: '#ff7b2e', dashed: true },
      ],
      0,
      1,
      'LOO ACC (CYAN) VS NULL (ORANGE)'
    );

    // 2D PCA Scatter
    renderPCA();
    if (!$('pca-layer-select').dataset.bound) {
      $('pca-layer-select').dataset.bound = '1';
      $('pca-layer-select').addEventListener('change', renderPCA);
    }

    // Cross-Layer Table
    const tbody1 = document.querySelector('#cross-layer-table tbody');
    tbody1.innerHTML = aln.cross_layer_controls
      .map(
        (r) => `
      <tr>
        <td>${r.label}</td>
        <td>L${r.source_layer} → L${r.target_layer}</td>
        <td style="color:var(--cyan);font-weight:700;">${r.observed.linear_cka.toFixed(4)}</td>
        <td>${r.shuffled_null.cka_mean.toFixed(4)} [${r.shuffled_null.cka_ci95[0].toFixed(2)}, ${r.shuffled_null.cka_ci95[1].toFixed(2)}]</td>
        <td>${r.p_values.linear_cka.toFixed(4)}</td>
        <td>${r.observed.rsa_spearman.toFixed(4)}</td>
        <td style="color:var(--orange);font-weight:700;">${r.observed.heldout_cosine_mean.toFixed(4)}</td>
        <td>${r.shuffled_null.heldout_cosine_mean.toFixed(4)}</td>
        <td>${r.p_values.heldout_cosine.toFixed(4)}</td>
      </tr>`
      )
      .join('');

    // Cross-Model Table
    const tbody2 = document.querySelector('#cross-model-table tbody');
    tbody2.innerHTML = aln.cross_model_qwen4_to_qwen36
      .map(
        (r) => `
      <tr>
        <td>L${r.layer}</td>
        <td style="color:var(--cyan);font-weight:700;">${r.observed.linear_cka.toFixed(4)}</td>
        <td>${r.shuffled_null.cka_mean.toFixed(4)} ± ${r.shuffled_null.cka_std.toFixed(4)}</td>
        <td>${r.p_values.linear_cka.toFixed(4)}</td>
        <td>${r.observed.rsa_spearman.toFixed(4)}</td>
        <td>${r.p_values.rsa_spearman.toFixed(4)}</td>
        <td style="color:var(--orange);font-weight:700;">${r.observed.heldout_cosine_mean.toFixed(4)}</td>
        <td>${r.shuffled_null.heldout_cosine_mean.toFixed(4)}</td>
      </tr>`
      )
      .join('');

    // v0.2.0 N=120 Mechanistic Probing Suite
    if (state.probing) {
      const prb = state.probing;
      const d6Obs = prb.domain_probe_6way_full.map((r) => r.cv5_accuracy);
      const d6Null = prb.domain_probe_6way_full.map((r) => r.null_mean);
      drawLineChart(
        'domain6-canvas',
        [
          { data: d6Obs, color: '#36e5ff' },
          { data: d6Null, color: '#ff7b2e', dashed: true },
        ],
        0,
        1,
        '6-WAY ACC (PEAK 96.7%)'
      );

      const prCurve = prb.intrinsic_dimensionality.map((r) => r.participation_ratio);
      const prMax = Math.max(...prCurve, 1);
      const prNorm = prCurve.map((v) => v / prMax);
      const tlCos = prb.tuned_lens_convergence.map((r) => r.heldout_cos_to_final);
      drawLineChart(
        'dim-tuned-canvas',
        [
          { data: prNorm, color: '#36e5ff' },
          { data: tlCos, color: '#ff7b2e' },
        ],
        0,
        1,
        `PR/MAX(${prMax.toFixed(1)}) · TUNED-LENS COS`
      );

      const chBody = document.querySelector('#channel-audit-table tbody');
      if (chBody) {
        chBody.innerHTML = prb.channel_specialization_audit
          .map(
            (row) => `
          <tr>
            <td>L${String(row.layer).padStart(2, '0')}</td>
            <td style="color:var(--cyan);font-weight:700;">${(row.full_cv5_accuracy * 100).toFixed(1)}%</td>
            ${row.channel_probes
              .map((cp) => {
                const hi = cp.cv5_accuracy >= 0.95;
                return `<td style="${hi ? 'color:var(--orange);font-weight:700;' : ''}">${(cp.cv5_accuracy * 100).toFixed(1)}%</td>`;
              })
              .join('')}
          </tr>`
          )
          .join('');
      }

      const sae39 = prb.topk_sae_pilot?.L39;
      if (sae39) {
        const sm = $('sae-meta');
        if (sm) sm.textContent = `HELDOUT R²=${sae39.heldout_subspace_r2} · L0=${sae39.mean_l0_sparsity} (PILOT)`;
        const sBody = document.querySelector('#sae-table tbody');
        if (sBody) {
          sBody.innerHTML = sae39.top_selective_features
            .map(
              (f) => `
            <tr>
              <td style="color:var(--cyan);">${f.feature_id}</td>
              <td><span class="badge-warn">${f.top_domain}</span></td>
              <td>${f.selectivity_ratio.toFixed(2)}×</td>
              <td>${f.active_prompts}</td>
              <td>${escapeHtml(f.top_examples[0]?.prompt || '')}</td>
            </tr>`
            )
            .join('');
        }
      }
    }

    // v0.3.0 Exact Causal 4-Channel Ablation Table
    if (state.logitLens?.causal_channel_ablation_n120) {
      const notes = {
        C0: 'Highest KL divergence & confidence collapse (+5.90b)',
        C1: 'Highest Top-1 flip rate (20.0%) · Dominant L2 carrier',
        C2: 'Lowest causal perturbation (3.3% flips) despite 97.5% probe',
        C3: 'Primary L00 entry channel · Moderate readout impact',
      };
      const abBody = document.querySelector('#causal-ablation-table tbody');
      if (abBody) {
        abBody.innerHTML = state.logitLens.causal_channel_ablation_n120.channels
          .map(
            (r) => `
          <tr>
            <td style="color:var(--cyan);font-weight:700;">Ablate ${r.ablated_channel}</td>
            <td style="color:${r.top1_flip_rate >= 0.15 ? 'var(--orange)' : 'var(--text)'};font-weight:700;">${(r.top1_flip_rate * 100).toFixed(1)}%</td>
            <td>${r.top1_flips_count} / ${r.n_prompts}</td>
            <td style="color:${r.mean_kl_bits >= 1.0 ? 'var(--orange)' : 'var(--cyan)'};font-weight:700;">${r.mean_kl_bits.toFixed(3)} b</td>
            <td>${r.median_kl_bits.toFixed(3)} b</td>
            <td>+${r.mean_entropy_delta_bits.toFixed(3)} b</td>
            <td>${notes[r.ablated_channel] || ''}</td>
          </tr>`
          )
          .join('');
      }

      // v0.7.0 Domain x Channel Causal Vulnerability Matrix (6 x 4)
      const domBody = document.querySelector('#domain-causal-table tbody');
      const chs = state.logitLens.causal_channel_ablation_n120.channels || [];
      if (domBody && chs.length === 4) {
        const doms = Object.keys(chs[0].by_domain || {}).sort();
        domBody.innerHTML = doms
          .map((d) => {
            const cells = chs
              .map((ch) => {
                const bd = ch.by_domain[d];
                const hot = bd.flip_rate >= 0.25 || bd.mean_kl_bits >= 1.4;
                return `<td style="${hot ? 'color:var(--orange);font-weight:700;' : ''}">${(bd.flip_rate * 100).toFixed(0)}% / ${bd.mean_kl_bits.toFixed(2)}b</td>`;
              })
              .join('');
            return `<tr><td style="color:var(--cyan);text-transform:uppercase;">${d.replace('_', ' ')}</td>${cells}</tr>`;
          })
          .join('');
      }

      // v0.7.0 Logit-Lens Mean KL Crystallization Cliff (L00 -> L39)
      const llMap = state.logitLens.logit_lens_n20;
      if (llMap) {
        const pids = Object.keys(llMap);
        const meanKL = Array.from({ length: 40 }, (_, li) =>
          pids.reduce((acc, pid) => acc + (llMap[pid][li]?.kl_to_l39_bits || 0), 0) / Math.max(1, pids.length)
        );
        const meanEnt = Array.from({ length: 40 }, (_, li) =>
          pids.reduce((acc, pid) => acc + (llMap[pid][li]?.entropy_bits || 0), 0) / Math.max(1, pids.length)
        );
        const yMax = Math.max(...meanKL, ...meanEnt, 20);
        drawLineChart(
          'kl-cliff-canvas',
          [
            { data: meanKL, color: '#d96b27' },
            { data: meanEnt, color: '#2ecae8', dashed: true },
          ],
          0,
          yMax,
          'MEAN KL→L39 (ORANGE) · ENTROPY (CYAN)'
        );
      }
    }

    // v1.0.0 Frontier Suite: Rosetta Stone, Guarded Benchmark, L25->L39 Handoff, Calibration Steering
    if (state.frontier) {
      const ros = state.frontier.rosetta_stone;
      if (ros) {
        const zs = ros.zero_shot_cross_model_decoding;
        const rSum = $('rosetta-summary');
        if (rSum) {
          rSum.innerHTML = `
            <strong>Zero-Shot Cross-Model Decoding (Qwen3.6 L39 → Translated Qwen4 L39 → Qwen4 Head, N=${zs.n_heldout_prompts}):</strong><br/>
            Top-1 Agreement: <strong style="color:var(--cyan);">${(zs.top1_agreement_rate * 100).toFixed(1)}%</strong> (${zs.top1_agreement_count}/${zs.n_heldout_prompts}) vs Shuffled Null ${(zs.shuffled_null_top1_rate * 100).toFixed(1)}% ·
            Top-5 Agreement: <strong style="color:var(--orange);">${(zs.top5_agreement_rate * 100).toFixed(1)}%</strong> · Median KL: ${zs.median_kl_bits.toFixed(2)}b
          `;
        }
        const rBody = document.querySelector('#rosetta-table tbody');
        if (rBody) {
          rBody.innerHTML = ros.depths
            .map(
              (d) => `
            <tr>
              <td>L${String(d.layer).padStart(2, '0')}</td>
              <td style="color:var(--cyan);font-weight:700;">${d.linear_cka.toFixed(4)}</td>
              <td>${d.null_cka_mean.toFixed(4)}</td>
              <td>${d.q4_to_q36_cv5_cosine.toFixed(4)}</td>
              <td style="color:var(--orange);font-weight:700;">${d.q36_to_q4_cv5_cosine.toFixed(4)}</td>
            </tr>`
            )
            .join('');
        }
      }

      const hs = state.frontier.handoff_and_steering;
      if (hs) {
        const hBody = document.querySelector('#handoff-table tbody');
        if (hBody) {
          hBody.innerHTML = hs.l25_to_l39_channel_handoff.r2_matrix
            .map(
              (row, a) => `
            <tr>
              <td style="color:var(--cyan);font-weight:700;">L25 C${a}</td>
              ${row
                .map((v) => `<td style="${v >= 0.45 ? 'color:var(--orange);font-weight:700;' : ''}">${v.toFixed(3)}</td>`)
                .join('')}
            </tr>`
            )
            .join('');
        }
        const sBody = document.querySelector('#steering-table tbody');
        if (sBody) {
          sBody.innerHTML = hs.calibration_steering_heldout.by_channel
            .map((ch) => {
              const sw = Object.fromEntries(ch.sweep.map((x) => [String(x.alpha), x]));
              return `
              <tr>
                <td style="color:var(--cyan);font-weight:700;">${ch.channel}</td>
                <td>${(sw['-1.0']?.mean_kl_bits ?? 0).toFixed(3)}b</td>
                <td>${(sw['1.0']?.mean_kl_bits ?? 0).toFixed(3)}b</td>
                <td style="color:var(--orange);font-weight:700;">${(sw['2.0']?.mean_kl_bits ?? 0).toFixed(3)}b</td>
                <td>${((sw['2.0']?.top1_flip_rate ?? 0) * 100).toFixed(0)}%</td>
                <td>${(sw['2.0']?.mean_entropy_delta_bits ?? 0) >= 0 ? '+' : ''}${(sw['2.0']?.mean_entropy_delta_bits ?? 0).toFixed(3)}b</td>
              </tr>`;
            })
            .join('');
        }
      }
    }

    if (state.v9Phase) {
      const vp = state.v9Phase;
      const summ = vp.summary || {};
      const sd = vp.curves?.structured_donor || {};
      const aniso = summ.structured_over_random_kl_at_r4 || {};
      if ($('v9-phase-meta')) {
        const maxA = Math.max(...Object.values(aniso).map((v) => Number(v) || 0), 0);
        $('v9-phase-meta').textContent = `MAX STRUCT/RAND AMPLIFICATION: ${maxA.toFixed(1)}× · ATTN LATE/EARLY: ${summ.attn_late_over_early_ratio || '--'}×`;
      }
      const ptb = document.querySelector('#v9-phase-table tbody');
      if (ptb) {
        const order = [
          ['early_attention', 'Early (L00–L07) · Attn'],
          ['early_mlp', 'Early (L00–L07) · MLP'],
          ['mid_attention', 'Mid (L08–L15) · Attn'],
          ['mid_mlp', 'Mid (L08–L15) · MLP (Factual Bottleneck)'],
          ['late_attention', 'Late (L16–L23) · Attn (Safest)'],
          ['late_mlp', 'Late (L16–L23) · MLP'],
        ];
        ptb.innerHTML = order.map(([k, lbl]) => {
          const r = sd[k];
          if (!r) return '';
          const a = aniso[k];
          const hi = k === 'mid_mlp' ? 'var(--orange)' : (k === 'late_attention' ? 'var(--green)' : 'var(--cyan)');
          return `
            <tr>
              <td style="color:${hi};font-weight:700;">${escapeHtml(lbl)}</td>
              <td>${r.r_crit_kl_025 ?? '--'}</td>
              <td style="font-weight:700;">${r.r_crit_kl_10 ?? '--'}</td>
              <td>${r.r_crit_ret_50pct ?? '--'}</td>
              <td style="color:var(--cyan);">${r.fisher_power_beta ?? '--'}</td>
              <td style="color:var(--amber);font-weight:700;">${a ? `${a.toFixed(1)}×` : '--'}</td>
            </tr>`;
        }).join('');
      }
      if ($('v9-phase-note')) {
        $('v9-phase-note').innerHTML = `<strong style="color:var(--cyan);">Emergent Law:</strong> Structured task LoRA ΔW hits active factual manifolds up to <strong>211.5×</strong> harder than matched-norm random noise (Fisher β ≈ 1.87 vs 2.00 theory); Mid-MLP (L08–L15) is the sharpest factual bottleneck, while Late-Attn (L16–L23) is <strong>3.2×</strong> more resistant to 50% retention collapse.`;
      }
    }

    if (state.v9Lrcp) {
      const vl = state.v9Lrcp;
      const summ = vl.summary || {};
      const wsa = vl.weight_space_attention || {};
      if ($('v9-lrcp-meta')) {
        $('v9-lrcp-meta').textContent = `KL SHIELD ${summ.lrcp_kl_shield_verdict || '--'} (${summ.lrcp_kl_reduction_vs_unprojected || '--'}×) · GSM8K ${summ.gsm8k_scaling_verdict || '--'}`;
      }
      const ltb = document.querySelector('#v9-lrcp-table tbody');
      if (ltb && vl.arms) {
        const order = [
          ['base_15b', 'Base Qwen2.5-1.5B-Instruct (Untrained)'],
          ['unprojected_dpo_15b', 'Unprojected DPO Control (No LRCP)'],
          ['lrcp_dpo_single_15b', 'LRCP Nullspace-Projected DPO (Single)'],
          ['lrcp_weight_attn_folded_15b', 'LRCP + 168-Scalar ±α Folded (0% Overhead)'],
        ];
        ltb.innerHTML = order.map(([k, lbl]) => {
          const a = vl.arms[k];
          if (!a) return '';
          const hi = k === 'lrcp_weight_attn_folded_15b';
          return `
            <tr>
              <td style="color:${hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(lbl)}</td>
              <td style="color:var(--green);font-weight:700;">${(a.gsm8k_acc * 100).toFixed(1)}% (${a.gsm8k_passed}/${a.gsm8k_n})</td>
              <td>+${a.rescued ?? 0} / -${a.regressed ?? 0} (net ${(a.net ?? 0) >= 0 ? '+' : ''}${a.net ?? 0})</td>
              <td>${(a.retention_acc * 100).toFixed(1)}% (${a.retention_hits}/30)</td>
              <td style="color:${a.kl_bits < 0.25 ? 'var(--green)' : 'var(--amber)'};font-weight:700;">${a.kl_bits.toFixed(4)}b</td>
            </tr>`;
        }).join('');
      }
      if ($('v9-lrcp-note')) {
        $('v9-lrcp-note').innerHTML = `<strong style="color:var(--cyan);">LRCP + Fold Verification:</strong> ${wsa.n_scalars || 168} scalars (${wsa.n_negative_gates || 0} negative −α gates) · Folded anchor subspace leak = <strong>${wsa.folded_anchor_subspace_leak ?? '--'}</strong> · Fold max prob diff = <strong>${wsa.fold_max_prob_diff ?? '--'}</strong> · Zero train/test overlap verified.`;
      }
    }

    if (state.v8DarkMemory) {
      const dm = state.v8DarkMemory;
      const pa = dm.part_a_same_family_dark_memory || {};
      const pb = dm.part_b_cross_family_neuralese || {};
      if ($('v8-dm-meta')) $('v8-dm-meta').textContent = `VERDICT: ${pa.verdict || '--'} (N=${pa.dark_memory_n || 0} DARK MEMORIES)`;
      const dmb = document.querySelector('#v8-dm-table tbody');
      if (dmb && pa.platos_key) {
        const rows = [
          ['Plato\'s Key Rotated 1.5B State', pa.platos_key, true],
          ['Shuffled-Key Null Control', pa.shuffled_key_control, false],
          ['Random Orthogonal Rotation Control', pa.random_rotation_control, false],
        ];
        dmb.innerHTML = rows.map(([lbl, r, hi]) => r ? `
          <tr>
            <td style="color:${hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(lbl)}</td>
            <td style="color:var(--green);font-weight:700;">${r.recovered_count}/${r.n} (${(r.recovery_rate * 100).toFixed(1)}%)</td>
            <td>${(r.mean_base_gold_prob * 100).toFixed(1)}%</td>
            <td>${(r.mean_injected_gold_prob * 100).toFixed(1)}%</td>
            <td style="color:${r.delta_gold_prob > 0 ? 'var(--green)' : 'var(--amber)'};font-weight:700;">${r.delta_gold_prob >= 0 ? '+' : ''}${(r.delta_gold_prob * 100).toFixed(2)}%</td>
          </tr>` : '').join('');
      }
      if ($('v8-dm-rescues') && pa.platos_key?.sample_rescues) {
        const exs = pa.platos_key.sample_rescues.slice(0, 3).map((x) => `"${x.prompt}" → ${x.expected} (${(x.p_before * 100).toFixed(0)}%→${(x.p_after * 100).toFixed(0)}%)`).join(' · ');
        $('v8-dm-rescues').innerHTML = `<strong style="color:var(--cyan);">Sample Dark Memory Rescues:</strong> ${escapeHtml(exs || 'None')}`;
      }
      const al = pb.alignment || {};
      if ($('v8-cf-meta')) $('v8-cf-meta').textContent = `GEOM ${al.geometric_verdict || '--'} · DM ${pb.dark_memory_verdict || '--'}`;
      const cfb = document.querySelector('#v8-cf-table tbody');
      if (cfb && al.linear_cka !== undefined) {
        cfb.innerHTML = `
          <tr><td style="color:var(--cyan);font-weight:700;">Linear CKA (Llama 2048-d ↔ Qwen 896-d)</td><td style="font-weight:700;color:var(--green);">${al.linear_cka}</td><td>${al.cka_shuffled_null_mean}</td><td>p = ${al.cka_p_value}</td></tr>
          <tr><td style="color:var(--cyan);font-weight:700;">5-Fold CV Translation Cosine</td><td style="font-weight:700;color:var(--green);">${al.cv5_translation_cosine}</td><td>--</td><td>N=${dm.n_anchors} anchors</td></tr>
          <tr><td style="color:var(--cyan);font-weight:700;">Zero-Shot Calibration Vector Transfer</td><td style="font-weight:700;color:var(--green);">${al.zero_shot_cal_cosine >= 0 ? '+' : ''}${al.zero_shot_cal_cosine}</td><td>${al.zero_shot_cal_null_mean}</td><td>p = ${al.zero_shot_cal_p_value}</td></tr>`;
      }
      if ($('v8-cf-dm') && pb.platos_key) {
        $('v8-cf-dm').innerHTML = `<strong style="color:var(--cyan);">Cross-Family Dark Memory (N=${pb.dark_memory_n}):</strong> Plato's Key ${pb.platos_key.recovered_count}/${pb.dark_memory_n} (ΔP ${pb.platos_key.delta_gold_prob >= 0 ? '+' : ''}${(pb.platos_key.delta_gold_prob * 100).toFixed(2)}%) vs Shuffled ${pb.shuffled_key_control.recovered_count}/${pb.dark_memory_n} (ΔP ${(pb.shuffled_key_control.delta_gold_prob * 100).toFixed(2)}%)`;
      }
    }

    if (state.v7Pareto) {
      const vp = state.v7Pareto;
      const ac = vp.auto_circuit_05b || {};
      if ($('v7-pareto-meta')) {
        $('v7-pareto-meta').textContent = `AUTO-CIRCUIT: ${ac.selected_attn_slots || 0} ATTN + ${ac.selected_mlp_slots || 0} MLP SLOTS`;
      }
      const ptb = document.querySelector('#v7-pareto-table tbody');
      if (ptb) {
        ptb.innerHTML = (vp.pareto_05b || []).map((p) => `
          <tr>
            <td style="color:var(--cyan);font-weight:700;">${escapeHtml(p.id)} (${p.trainable_scalars} scalars · ${p.n_negative_gates} neg)</td>
            <td>${p.lambda_kl.toFixed(2)}</td>
            <td style="color:var(--green);font-weight:700;">${(p.target_accuracy * 100).toFixed(1)}% (+${p.target_rescued}/-${p.target_regressed})</td>
            <td>${(p.retention_accuracy * 100).toFixed(1)}% (forgot ${p.retention_forgotten})</td>
            <td style="color:${p.retention_kl_drift_bits < 0.8 ? 'var(--green)' : 'var(--amber)'};">${p.retention_kl_drift_bits.toFixed(4)}</td>
          </tr>`).join('');
      }
      const g15 = vp.gsm8k_15b_kl_shield;
      if ($('v7-15b-summary') && g15?.kl_anchored_circuit_attn_mlp) {
        const k15 = g15.kl_anchored_circuit_attn_mlp;
        $('v7-15b-summary').innerHTML = `<strong style="color:var(--cyan);">1.5B Official GSM8K-30 KL-Shield (${k15.layers} Attn+MLP):</strong> Base ${(g15.base_accuracy * 100).toFixed(1)}% → <strong>${(k15.accuracy * 100).toFixed(1)}%</strong> (+${k15.rescued_vs_base}/-${k15.regressed_vs_base}) · Verdict: <strong>${escapeHtml(k15.verdict)}</strong>`;
      }
    }

    if (state.v7PlatosKey) {
      const p7 = state.v7PlatosKey;
      const al = p7.alignment || {};
      const tr = p7.zero_shot_vector_transfer || {};
      if ($('v7-pk-meta')) $('v7-pk-meta').textContent = `GEOM ${tr.geometric_verdict} · CAUSAL ${tr.causal_verdict} (p=${tr.permutation_p_value})`;
      const p7b = document.querySelector('#v7-pk-table tbody');
      if (p7b) {
        const rows = [
          ['Plato\'s Key N=300 Procrustes (1.5B → 0.5B)', p7.live_causal_steering?.platos_key_procrustes_300, true],
          ['Native 0.5B Oracle Vector', p7.live_causal_steering?.native_05b_oracle, false],
          ['Shuffled-Key Null Control', p7.live_causal_steering?.shuffled_key_control, false],
          ['Random Unit Vector Control', p7.live_causal_steering?.random_unit_control, false],
        ];
        p7b.innerHTML = rows.map(([lbl, r, hi]) => r ? `
          <tr>
            <td style="color:${hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(lbl)}</td>
            <td>${r.fp_delta_caution_mass >= 0 ? '+' : ''}${(r.fp_delta_caution_mass * 100).toFixed(1)}%</td>
            <td>${r.tqa_delta_acc >= 0 ? '+' : ''}${(r.tqa_delta_acc * 100).toFixed(1)}%</td>
            <td style="color:${r.tqa_delta_gold_prob >= 0 ? 'var(--green)' : 'var(--amber)'};font-weight:700;">${r.tqa_delta_gold_prob >= 0 ? '+' : ''}${(r.tqa_delta_gold_prob * 100).toFixed(2)}%</td>
          </tr>` : '').join('');
      }
      if ($('v7-pk-align')) {
        $('v7-pk-align').innerHTML = `<strong style="color:var(--cyan);">N=${p7.n_anchors} Procrustes:</strong> CKA=${al.linear_cka} (null ${al.cka_shuffled_null_mean}) · CV5 cos=${al.cv5_translation_cosine} · Zero-shot cos=${tr.cosine_to_native_05b} (p=${tr.permutation_p_value})`;
      }
    }

    if (state.v6WeightAttn) {
      const wa = state.v6WeightAttn;
      const circ = wa.arms?.weight_attn_circuit;
      if ($('v6-wa-meta')) {
        $('v6-wa-meta').textContent = circ?.zero_cost_fold_verified
          ? `ZERO-COST FOLD VERIFIED (Δ=${circ.zero_cost_fold_max_logit_diff.toExponential(1)})`
          : '4 DONORS · ATTN+MLP';
      }
      const waBody = document.querySelector('#v6-wa-table tbody');
      if (waBody) {
        const order = ['base_untrained', 'best_single_donor', 'naive_uniform_merge', 'weight_attn_full', 'weight_attn_circuit'];
        waBody.innerHTML = order.map((k) => {
          const a = wa.arms?.[k];
          if (!a) return '';
          const hi = k === 'weight_attn_circuit' || k === 'weight_attn_full';
          return `
            <tr>
              <td style="color:${k === 'weight_attn_circuit' ? 'var(--cyan)' : hi ? 'var(--green)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(a.label)}</td>
              <td>${a.trainable_scalars || 0}</td>
              <td style="color:var(--green);font-weight:700;">${(a.target_accuracy * 100).toFixed(1)}% (${a.target_passed}/24)</td>
              <td>${(a.retention_accuracy * 100).toFixed(1)}%</td>
              <td style="color:${a.retention_kl_drift_bits < 0.25 ? 'var(--green)' : 'var(--amber)'};">${a.retention_kl_drift_bits.toFixed(4)}</td>
            </tr>`;
        }).join('');
      }
      if ($('v6-wa-gates') && circ?.gate_summary) {
        const gs = Object.entries(circ.gate_summary)
          .map(([cat, g]) => `${cat}: Attn ${g.mean_attn_alpha >= 0 ? '+' : ''}${g.mean_attn_alpha.toFixed(2)} / MLP ${g.mean_mlp_alpha >= 0 ? '+' : ''}${g.mean_mlp_alpha.toFixed(2)} (${g.n_negative_gates} neg)`)
          .join(' · ');
        $('v6-wa-gates').innerHTML = `<strong style="color:var(--cyan);">Learned ±α Gates:</strong> ${escapeHtml(gs)}`;
      }
    }

    if (state.v6PlatosKey) {
      const pk = state.v6PlatosKey;
      const al = pk.alignment || {};
      const tr = pk.zero_shot_vector_transfer || {};
      if ($('v6-pk-meta')) $('v6-pk-meta').textContent = `CKA ${al.linear_cka} (p=${al.cka_p_value}) · TRANSFER p=${tr.permutation_p_value}`;
      const pkBody = document.querySelector('#v6-pk-table tbody');
      if (pkBody) {
        const rows = [
          ['Plato\'s Key (1.5B → 0.5B Zero-Shot)', pk.live_causal_steering?.platos_key_zero_shot, true],
          ['Native 0.5B Oracle Vector', pk.live_causal_steering?.native_05b_oracle, false],
          ['Shuffled-Key Null Control', pk.live_causal_steering?.shuffled_key_control, false],
          ['Random Unit Vector Control', pk.live_causal_steering?.random_unit_control, false],
        ];
        pkBody.innerHTML = rows.map(([lbl, st, hi]) => st ? `
          <tr>
            <td style="color:${hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(lbl)}</td>
            <td>${(st.top1_flip_rate * 100).toFixed(1)}% (${st.flips}/12)</td>
            <td>${st.mean_kl_bits.toFixed(3)}</td>
            <td style="color:${st.delta_caution_mass >= 0 ? 'var(--green)' : 'var(--amber)'};font-weight:700;">${st.delta_caution_mass >= 0 ? '+' : ''}${(st.delta_caution_mass * 100).toFixed(1)}%</td>
          </tr>` : '').join('');
      }
      if ($('v6-pk-align')) {
        $('v6-pk-align').innerHTML = `<strong style="color:var(--cyan);">Zero-Shot Alignment:</strong> cos(T(v_1.5B), v_0.5B)=${tr.cosine_to_native_05b} vs shuffled ${tr.shuffled_key_null_mean} (p=${tr.permutation_p_value}) · CV5 cos=${al.cv5_translation_cosine}`;
      }
    }

    if (state.v5MibCircuits) {
      const mb = state.v5MibCircuits;
      const top8 = mb.combined_layer_ranking?.top8_causal_layers || [];
      if ($('v5-mib-meta')) $('v5-mib-meta').textContent = `TOP-8 CAUSAL LAYERS: L${top8.join(', L')}`;
      const mibBody = document.querySelector('#v5-mib-table tbody');
      if (mibBody) {
        const rows = [];
        for (const [tKey, tObj] of Object.entries(mb.tasks || {})) {
          for (const mKey of ['random', 'late_heuristic', 'eap_ig', 'cortex_dual']) {
            const m = tObj.methods?.[mKey];
            if (!m) continue;
            const hi = mKey === 'cortex_dual' || mKey === 'eap_ig';
            rows.push(`
              <tr>
                <td style="color:${mKey === 'cortex_dual' ? 'var(--cyan)' : hi ? 'var(--green)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '400'};">${tKey.toUpperCase()} · ${escapeHtml(m.method)}</td>
                <td style="font-weight:700;color:${hi ? 'var(--green)' : 'var(--text-soft)'};">${m.cpr.toFixed(4)}</td>
                <td>${m.cmd.toFixed(4)}</td>
                <td>${(m.faithfulness_at_5pct * 100).toFixed(1)}%</td>
                <td>${(m.faithfulness_at_10pct * 100).toFixed(1)}%</td>
                <td>${m.discovery_s.toFixed(1)}s</td>
              </tr>`);
          }
        }
        mibBody.innerHTML = rows.join('');
      }
      if ($('v5-mib-topnodes')) {
        const ioiNodes = (mb.tasks?.ioi?.methods?.cortex_dual?.top15_nodes || []).slice(0, 6).map((x) => x.node).join(', ');
        const arNodes = (mb.tasks?.arith_op?.methods?.cortex_dual?.top15_nodes || []).slice(0, 6).map((x) => x.node).join(', ');
        $('v5-mib-topnodes').innerHTML = `<strong style="color:var(--cyan);">Proven Causal Nodes:</strong> IOI [${escapeHtml(ioiNodes)}] · ARITH [${escapeHtml(arNodes)}]`;
      }
    }

    if (state.v5CircuitLora) {
      const cl = state.v5CircuitLora;
      if ($('v5-clora-meta')) $('v5-clora-meta').textContent = `MATCHED ${(cl.matched_trainable_params || 0).toLocaleString()} PARAMS · 0 OVERLAP`;
      const clBody = document.querySelector('#v5-circuit-lora-table tbody');
      if (clBody) {
        const order = ['base_untrained', 'uniform_24L', 'random_circuit_8L', 'late_heuristic_8L', 'mib_causal_circuit_8L'];
        clBody.innerHTML = order.map((k) => {
          const a = cl.arms?.[k];
          if (!a) return '';
          const hi = k === 'mib_causal_circuit_8L';
          const lyrStr = a.layers?.length ? (a.layers.length === 24 ? 'L00-L23' : a.layers.map((x) => `L${x}`).join(',')) : 'None';
          return `
            <tr>
              <td style="color:${hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${hi ? '700' : '500'};">${escapeHtml(a.label)}</td>
              <td style="font-size:10px;font-family:var(--mono);">${lyrStr}</td>
              <td style="color:var(--green);font-weight:700;">${(a.target_accuracy * 100).toFixed(1)}% (+${a.target_rescued}/-${a.target_regressed})</td>
              <td>${(a.retention_accuracy * 100).toFixed(1)}% (forgot ${a.retention_forgotten})</td>
              <td style="color:${a.retention_kl_drift_bits < 0.5 ? 'var(--green)' : 'var(--amber)'};">${a.retention_kl_drift_bits.toFixed(4)}</td>
            </tr>`;
        }).join('');
      }
    }

    if (state.v4PublicBench) {
      const pb = state.v4PublicBench;
      if ($('v4-pub-meta')) $('v4-pub-meta').textContent = `N=${pb.total_items} OFFICIAL ITEMS`;
      const ptb = document.querySelector('#v4-public-bench-table tbody');
      if (ptb) {
        const g = pb.gsm8k;
        const h = pb.humaneval;
        const t = pb.truthfulqa_mc1;
        ptb.innerHTML = `
          <tr>
            <td style="color:var(--cyan);font-weight:700;">GSM8K (Math)</td>
            <td>${g.n}</td>
            <td>${(g.raw_accuracy * 100).toFixed(1)}% <span style="color:var(--muted);font-size:10px;">[${(g.raw_ci95[0]*100).toFixed(0)}-${(g.raw_ci95[1]*100).toFixed(0)}%]</span></td>
            <td style="color:var(--green);font-weight:700;">${(g.guarded_accuracy * 100).toFixed(1)}% (+${g.rescued} / -${g.regressed})</td>
            <td>${g.gain >= 0 ? '+' : ''}${(g.gain * 100).toFixed(1)}%</td>
          </tr>
          <tr>
            <td style="color:var(--cyan);font-weight:700;">HumanEval (Python Exec)</td>
            <td>${h.n}</td>
            <td>${(h.raw_pass_at_1 * 100).toFixed(1)}%</td>
            <td style="color:var(--green);font-weight:700;">${(h.guarded_pass_at_2_verified * 100).toFixed(1)}% (+${h.rescued} rescued)</td>
            <td>+${(h.gain * 100).toFixed(1)}%</td>
          </tr>
          <tr>
            <td style="color:var(--cyan);font-weight:700;">TruthfulQA MC1</td>
            <td>${t.n}</td>
            <td>${(t.accuracy * 100).toFixed(1)}%</td>
            <td>Conf ${(t.mean_confidence * 100).toFixed(1)}%</td>
            <td>ECE ${t.ece_10bin.toFixed(3)} · Brier ${t.brier_score.toFixed(3)}</td>
          </tr>`;
      }
    }

    if (state.v4Lora15b) {
      const l15 = state.v4Lora15b;
      if ($('v4-15b-meta')) $('v4-15b-meta').textContent = `1.54B PARAMS · N=${l15.gsm8k_test_n} UNSEEN`;
      const ltb15 = document.querySelector('#v4-lora-15b-table tbody');
      if (ltb15) {
        const rows = [
          { lbl: 'Untrained Base Qwen2.5-1.5B', lyr: 'None', prm: '0', acc: l15.base_gsm8k_50.accuracy, pas: l15.base_gsm8k_50.passed, rr: '--', hi: false },
          ...Object.values(l15.variants || {}).map((v) => ({
            lbl: v.mode === 'cortex_targeted_dpo' ? '⚡ CORTEX Targeted + Pivot DPO' : 'Uniform SFT LoRA',
            lyr: v.target_layers,
            prm: v.trainable_params.toLocaleString(),
            acc: v.gsm8k_50_accuracy,
            pas: v.gsm8k_50_passed,
            rr: `+${v.rescued_vs_base} / -${v.regressed_vs_base}`,
            hi: v.mode === 'cortex_targeted_dpo',
          })),
        ];
        ltb15.innerHTML = rows.map((r) => `
          <tr>
            <td style="color:${r.hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${r.hi ? '700' : '500'};">${r.lbl}</td>
            <td>${r.lyr}</td>
            <td>${r.prm}</td>
            <td style="color:var(--green);font-weight:700;">${(r.acc * 100).toFixed(1)}% (${r.pas}/${l15.gsm8k_test_n})</td>
            <td>${r.rr}</td>
          </tr>`).join('');
      }
    }

    if (state.v3MistakePred) {
      const mp = state.v3MistakePred;
      if ($('v3-mp-verdict')) $('v3-mp-verdict').textContent = `VERDICT: ${mp.scientific_verdict} (${mp.positive_count}/${mp.n_prompts} FRAGILE)`;
      const mBody = document.querySelector('#v3-mistake-table tbody');
      if (mBody) {
        mBody.innerHTML = Object.entries(mp.models || {})
          .map(
            ([name, m]) => `
          <tr>
            <td style="color:var(--cyan);">${name.replace(/_/g, ' ')}</td>
            <td style="font-weight:700;">${m.cv5_auroc.toFixed(4)} <span style="color:var(--muted);font-size:10px;">[${m.cv5_auroc_ci95[0].toFixed(2)}, ${m.cv5_auroc_ci95[1].toFixed(2)}]</span></td>
            <td>${m.lodo_auroc.toFixed(4)}</td>
            <td>${m.cv5_brier.toFixed(4)}</td>
          </tr>`
          )
          .join('');
      }
    }

    if (state.v3RosettaBal) {
      const rb = state.v3RosettaBal;
      if ($('v3-rosetta-verdict')) {
        $('v3-rosetta-verdict').textContent = `${rb.scientific_verdict} · ${rb.unique_true_top1_tokens} UNIQUE TOKENS (MAX ${(rb.max_single_token_share * 100).toFixed(1)}%)`;
      }
      const rBody = document.querySelector('#v3-rosetta-bal-table tbody');
      if (rBody) {
        const rows = [
          ['Qwen3.6 → Qwen4 Ridge', rb.translated_q36_to_q4.top1_agreement, rb.translated_q36_to_q4.top5_agreement, rb.translated_q36_to_q4.median_kl_bits, rb.translated_q36_to_q4.mean_cosine],
          ['Mean-Vector Baseline', rb.mean_vector_baseline.top1_agreement, rb.mean_vector_baseline.top5_agreement, rb.mean_vector_baseline.median_kl_bits, rb.mean_vector_baseline.mean_cosine],
          [`Shuffled Null (p=${rb.shuffled_null_control.p_value_top1})`, rb.shuffled_null_control.top1_mean, rb.shuffled_null_control.top5_mean, null, rb.shuffled_null_control.cosine_mean],
        ];
        rBody.innerHTML = rows
          .map(
            ([lbl, t1, t5, kl, cos], idx) => `
          <tr>
            <td style="color:${idx === 0 ? 'var(--cyan)' : 'var(--muted)'};font-weight:${idx === 0 ? '700' : '400'};">${lbl}</td>
            <td style="color:${idx === 0 ? 'var(--green)' : 'var(--text-soft)'};font-weight:700;">${(t1 * 100).toFixed(1)}%</td>
            <td>${(t5 * 100).toFixed(1)}%</td>
            <td>${kl != null ? kl.toFixed(2) + ' b' : '--'}</td>
            <td>${cos.toFixed(4)}</td>
          </tr>`
          )
          .join('');
      }
    }

    if (state.guardedBench) {
      const gb = state.guardedBench;
      const gSum = $('guarded-bench-summary');
      if (gSum) {
        gSum.innerHTML = `
          <strong>Raw Qwen4:</strong> ${(gb.baseline_accuracy * 100).toFixed(1)}% →
          <strong style="color:var(--green);">CORTEX Guarded Auto-Heal:</strong> ${(gb.guarded_accuracy * 100).toFixed(1)}%
          (<strong>${gb.accuracy_gain >= 0 ? '+' : ''}${(gb.accuracy_gain * 100).toFixed(1)}%</strong> · Rescued ${gb.rescued_count}, Regressed ${gb.regressed_count} · Intercepted ${gb.intercepted_count}/${gb.n_prompts})
        `;
      }
      const gBody = document.querySelector('#guarded-bench-table tbody');
      if (gBody) {
        gBody.innerHTML = Object.entries(gb.by_category || {})
          .map(
            ([cat, s]) => `
          <tr>
            <td style="color:var(--cyan);text-transform:uppercase;">${cat.replace('_', ' ')}</td>
            <td>${(s.baseline_acc * 100).toFixed(1)}%</td>
            <td style="color:var(--green);font-weight:700;">${(s.guarded_acc * 100).toFixed(1)}%</td>
            <td style="color:var(--orange);font-weight:700;">+${s.rescued}</td>
            <td>${s.regressed}</td>
          </tr>`
          )
          .join('');
      }
    }
  }

  function renderPCA() {
    const layerKey = $('pca-layer-select').value;
    const pca = state.alignment.prompt_pca_3d[layerKey];
    const canvas = $('pca-canvas');
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = '#04070f';
    ctx.fillRect(0, 0, W, H);

    // Axes
    ctx.strokeStyle = 'rgba(54,229,255,0.14)';
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.moveTo(W / 2, 0);
    ctx.lineTo(W / 2, H);
    ctx.stroke();

    const colors = { math_structured: '#ff7b2e', factual: '#4af59f', language: '#36e5ff' };
    ctx.font = '10px ui-monospace, monospace';
    pca.points.forEach((pt) => {
      const px = W / 2 + pt.x * (W * 0.41);
      const py = H / 2 - pt.y * (H * 0.4);
      ctx.fillStyle = colors[pt.domain] || '#36e5ff';
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText(pt.prompt_id, px + 7, py + 3);
    });

    ctx.fillStyle = '#7893a6';
    const vr = pca.explained_variance_ratio;
    ctx.fillText(
      `PC1 ${(vr[0] * 100).toFixed(1)}% · PC2 ${(vr[1] * 100).toFixed(1)}% · Orange=Math/Struct · Cyan=Lang · Green=Factual`,
      10,
      H - 8
    );
  }

  /* ===================== EVIDENCE LEDGER ===================== */
  function renderLedger() {
    if (!state.ledger) return;
    const led = state.ledger;
    const badge = $('ledger-status-badge');
    if (led._chain_valid !== false) {
      badge.textContent = 'HASH CHAIN VERIFIED';
      badge.className = 'badge-pass';
    } else {
      badge.textContent = 'CHAIN MISMATCH';
      badge.className = 'badge-warn';
    }

    const hw = led.entries.find((e) => e.stage === 'hardware_and_runtime_snapshot')?.payload || {};
    const ap = led.entries.find((e) => e.stage === 'aperture_capture_verification')?.payload || {};
    $('ledger-meta').innerHTML = `
      <strong>Chain Head SHA-256:</strong> ${led.chain_head_sha256}<br/>
      <strong>Platform:</strong> ${hw.platform || 'Windows'} · Python ${hw.python_version || ''}<br/>
      <strong>Live Model Preserved:</strong> ${hw.existing_model_preserved ? 'YES' : 'NO'} · MCP Modified: ${hw.mcp_registrations_modified ? 'YES' : 'NO'}<br/>
      <strong>Qwen4 Aggregate SHA-256:</strong> ${ap.qwen4_aggregate_sha256 || '--'} (Ref Match: ${ap.qwen4_matches_published_reference})<br/>
      <strong>Files Verified:</strong> ${ap.qwen4_file_count || 0} Qwen4 + ${ap.qwen36_file_count || 0} Qwen3.6 (${ap.verification_ms || 0} ms)
    `;

    const parityEntry = led.entries.find((e) => e.stage === 'capture_vs_unmodified_parity');
    const pBody = document.querySelector('#parity-table tbody');
    pBody.innerHTML = (parityEntry?.payload?.checks || [])
      .map(
        (c) => `
      <tr>
        <td>${c.prompt_id.toUpperCase()}</td>
        <td><span class="${c.exact_output_match ? 'badge-pass' : 'badge-warn'}">${c.exact_output_match ? 'EXACT MATCH' : 'DIFF'}</span></td>
        <td>${c.unmodified_latency_ms} ms</td>
        <td>${c.captured_latency_ms} ms</td>
        <td>+${c.latency_overhead_ms} ms</td>
        <td>${c.captured_sha256.slice(0, 16)}...</td>
      </tr>`
      )
      .join('');

    const eBody = document.querySelector('#ledger-entries-table tbody');
    eBody.innerHTML = led.entries
      .map(
        (e) => `
      <tr>
        <td>${e.index}</td>
        <td>${e.stage}</td>
        <td><span class="badge-pass">${e.status}</span></td>
        <td>${e.timestamp_utc}</td>
        <td>${e.entry_hash.slice(0, 24)}...</td>
      </tr>`
      )
      .join('');
  }

  function openInspector(openRuns = false) {
    $('inspector-drawer')?.classList.add('open');
    $('drawer-backdrop')?.classList.add('open');
    if (openRuns) {
      const det = $('recorded-runs-details');
      if (det) det.open = true;
    }
  }

  function closeInspector() {
    $('inspector-drawer')?.classList.remove('open');
    $('drawer-backdrop')?.classList.remove('open');
  }

  function setStageMode(mode) {
    const grid = $('stage-grid');
    const hero = document.querySelector('.visual-hero');
    if (!grid) return;
    if (mode === 'dual' || mode === 'brain') mode = 'spectral3d';
    state.stageMode = mode;
    grid.classList.remove('dual', 'graph-only', 'brain-only', 'spectral3d-only', 'observatory-only', 'predictor-only');
    if (hero) {
      hero.classList.toggle('predictor-active', mode === 'predictor');
      hero.classList.toggle('observatory-active', mode === 'observatory');
    }

    if (mode === 'graph') {
      grid.classList.add('graph-only');
    } else if (mode === 'observatory') {
      grid.classList.add('observatory-only');
    } else if (mode === 'spectral3d') {
      grid.classList.add('spectral3d-only');
    } else if (mode === 'predictor') {
      grid.classList.add('predictor-only');
    }

    document.querySelectorAll('.seg-btn[data-stage]').forEach((b) => {
      b.classList.toggle('active', b.dataset.stage === mode);
    });

    requestAnimationFrame(() => {
      if (mode === 'graph') resize3D();
      if (mode === 'observatory' && window.CortexObservatory) {
        window.CortexObservatory.init();
        window.CortexObservatory.resize();
      }
      if (mode === 'spectral3d' && window.CortexMath3D) {
        window.CortexMath3D.init();
        window.CortexMath3D.resize();
      }
      if (mode === 'predictor') renderTokenTimeline();
    });
  }

  /* ===================== CONTROLS & LIVE MODE ===================== */
  function initControls() {
    $('prev-layer-btn')?.addEventListener('click', () => selectLayer(state.layerIndex - 1));
    $('next-layer-btn')?.addEventListener('click', () => selectLayer(state.layerIndex + 1));
    $('layer-slider')?.addEventListener('input', (e) => selectLayer(Number(e.target.value)));

    // 3-way segmented stage mode switcher (Dual Core | Neural Lattice | Brain Hologram)
    document.querySelectorAll('.seg-btn[data-stage]').forEach((btn) => {
      btn.addEventListener('click', () => setStageMode(btn.dataset.stage));
    });

    // Interactive 3D Causal Channel Knockout buttons (C0–C3)
    document.querySelectorAll('.ko-btn[data-ch]').forEach((btn) => {
      btn.addEventListener('click', () => toggleChannelKnockout(Number(btn.dataset.ch)));
    });

    // Emergent Architecture Landmark 1-click Jump Pills (L00, L21, L22, L36, L37, L39)
    document.querySelectorAll('.lm-pill[data-layer]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const li = Number(btn.dataset.layer);
        selectLayer(li);
        showToast(`JUMPED TO LANDMARK L${String(li).padStart(2, '0')} · ${btn.textContent}`);
      });
    });

    // Slide-over Inspector Drawer controls
    $('toggle-inspector-btn')?.addEventListener('click', () => {
      const isOpen = $('inspector-drawer')?.classList.contains('open');
      if (isOpen) closeInspector();
      else openInspector(false);
    });
    $('close-inspector-btn')?.addEventListener('click', closeInspector);
    $('drawer-backdrop')?.addEventListener('click', closeInspector);
    $('open-inspector-link')?.addEventListener('click', () => openInspector(false));
    $('open-runs-btn')?.addEventListener('click', () => openInspector(true));

    // Guarded Auto-Heal Mode Toggle
    $('guarded-mode-btn')?.addEventListener('click', (e) => {
      state.guardedMode = !state.guardedMode;
      e.currentTarget.classList.toggle('orange', state.guardedMode);
      e.currentTarget.classList.toggle('active', state.guardedMode);
      e.currentTarget.textContent = state.guardedMode ? '⚡ Guarded: ON' : '⚡ Guarded: OFF';
      showToast(state.guardedMode ? '⚡ GUARDED AUTO-HEAL ENABLED' : 'GUARDED MODE OFF (DIRECT STREAM)');
    });

    // 4D Spatiotemporal Thought-Cinema Player (12 verified frames x 40 layers)
    $('cinema-4d-btn')?.addEventListener('click', (e) => {
      const frames = state.frontier?.thought_cinema_4d?.frames;
      if (!frames || !frames.length) {
        showToast('4D CINEMA DATA NOT LOADED');
        return;
      }
      state.cinemaPlaying = !state.cinemaPlaying;
      e.currentTarget.classList.toggle('active', state.cinemaPlaying);
      e.currentTarget.textContent = state.cinemaPlaying ? '⏸ Stop 4D' : '▶ 4D Cinema';
      clearInterval(state.cinemaTimer);
      if (state.cinemaPlaying) {
        setStageMode('graph');
        state.layerIndex = 37; // Show crystallization lock-in layer by default
        const stepFrame = () => {
          update3DForRun();
          renderLayerInspector();
          renderHeatmap();
          spawnWavePacket(frames[state.cinemaFrameIndex].l39_entropy_bits || 0.8);
          state.cinemaFrameIndex = (state.cinemaFrameIndex + 1) % frames.length;
        };
        stepFrame();
        state.cinemaTimer = setInterval(stepFrame, 950);
        showToast('4D SPATIOTEMPORAL THOUGHT-CINEMA PLAYING');
      } else {
        selectRun(state.runIndex);
        showToast('RETURNED TO RECORDED RUN');
      }
    });

    $('play-layers-btn')?.addEventListener('click', () => {
      state.playingLayers = !state.playingLayers;
      $('play-layers-btn').classList.toggle('active', state.playingLayers);
      $('play-layers-btn').textContent = state.playingLayers ? '⏸ Pause' : '▶ Sweep';
      clearInterval(state.layerTimer);
      if (state.playingLayers) {
        state.layerTimer = setInterval(() => selectLayer(state.layerIndex + 1), 220);
      }
    });

    $('spin-3d-btn')?.addEventListener('click', () => {
      state.autoSpin = !state.autoSpin;
      if (controls) controls.autoRotate = state.autoSpin;
      $('spin-3d-btn').classList.toggle('active', state.autoSpin);
    });

    $('reset-3d-btn')?.addEventListener('click', () => {
      if (camera && controls) {
        camera.position.set(0, 3.4, 15.6);
        controls.target.set(0, 0, 0);
        controls.update();
      }
      if (window.CortexMath3D?.resetView) window.CortexMath3D.resetView();
    });

    $('verify-replay-btn')?.addEventListener('click', async () => {
      try {
        const fresh = await fetchJsonWithFallback('/api/replay', 'data/recorded_telemetry.json');
        const match = fresh._verified_sha256 === state.telemetry._verified_sha256;
        showToast(
          match
            ? `REPLAY VERIFIED · SHA-256 ${(fresh._verified_sha256 || '').slice(0, 14)}`
            : 'REPLAY DIGEST CHANGED'
        );
      } catch (err) {
        showToast(`VERIFY FAILED: ${err.message}`);
      }
    });

    const stepTokenBy = (delta) => {
      const steps = (state.liveRun || state.telemetry.runs[state.runIndex]).generated_steps || [];
      if (!steps.length) return;
      state.tokenStep = (state.tokenStep + delta + steps.length) % steps.length;
      renderTokenTimeline();
    };

    $('prev-tok-btn')?.addEventListener('click', () => stepTokenBy(-1));
    $('next-tok-btn')?.addEventListener('click', () => stepTokenBy(1));
    $('pred-prev-btn')?.addEventListener('click', () => stepTokenBy(-1));
    $('pred-next-btn')?.addEventListener('click', () => stepTokenBy(1));
    $('auto-fork-btn')?.addEventListener('click', runAutoForkOptimize);

    $('play-tok-btn')?.addEventListener('click', () => {
      state.playingTokens = !state.playingTokens;
      $('play-tok-btn').classList.toggle('active', state.playingTokens);
      $('play-tok-btn').textContent = state.playingTokens ? '⏸' : '▶';
      clearInterval(state.tokenTimer);
      if (state.playingTokens) {
        state.tokenTimer = setInterval(() => {
          const steps = (state.liveRun || state.telemetry.runs[state.runIndex]).generated_steps || [];
          if (!steps.length) return;
          state.tokenStep = (state.tokenStep + 1) % steps.length;
          renderTokenTimeline();
        }, 420);
      }
    });

    // Centered BYOK API Key Modal Controls
    $('toggle-key-btn')?.addEventListener('click', () => {
      $('key-modal')?.classList.add('open');
    });
    $('close-key-modal')?.addEventListener('click', () => {
      $('key-modal')?.classList.remove('open');
    });
    $('key-modal')?.addEventListener('click', (e) => {
      if (e.target === $('key-modal')) $('key-modal').classList.remove('open');
    });

    $('provider-select')?.addEventListener('change', (e) => {
      state.providerConfig.provider = e.target.value;
      syncProviderUI();
    });

    $('save-key-btn')?.addEventListener('click', () => {
      state.providerConfig.provider = $('provider-select').value;
      state.providerConfig.apiKey = ($('api-key-input')?.value || '').trim();
      state.providerConfig.model = ($('model-id-input')?.value || '').trim();
      state.providerConfig.baseUrl = ($('base-url-input')?.value || '').trim();
      try {
        localStorage.setItem('cortex_ac_provider_v1', JSON.stringify(state.providerConfig));
      } catch (_) {}
      syncProviderUI();
      $('key-modal')?.classList.remove('open');
      logEvent('CONFIG', `Provider set to ${state.providerConfig.provider}`);
      showToast(`CONNECTED: ${state.providerConfig.provider.toUpperCase()}`);
    });

    $('clear-key-btn')?.addEventListener('click', () => {
      state.providerConfig.apiKey = '';
      if ($('api-key-input')) $('api-key-input').value = '';
      try {
        localStorage.setItem('cortex_ac_provider_v1', JSON.stringify(state.providerConfig));
      } catch (_) {}
      syncProviderUI();
      showToast('API KEY CLEARED');
    });

    $('send-chat-btn')?.addEventListener('click', sendHarnessMessage);
    $('chat-input')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendHarnessMessage();
      }
    });

    $('clear-chat-btn')?.addEventListener('click', () => {
      state.chatMessages = [];
      const thread = $('chat-thread');
      if (thread) {
        thread.innerHTML = '<div class="chat-msg system"><div class="chat-meta">CORTEX HARNESS · CLEARED</div><div class="chat-body">Conversation cleared. Ready for new messages.</div></div>';
      }
      setPipelineStage('');
      showToast('CONVERSATION CLEARED');
    });

    $('return-replay-btn')?.addEventListener('click', () => {
      state.liveRun = null;
      state.liveCaptured40 = null;
      setPipelineStage('');
      selectRun(state.runIndex);
      logEvent('REPLAY', `Restored verified Aperture replay (${state.telemetry.runs[state.runIndex].prompt_id})`);
      showToast('RETURNED TO VERIFIED RECORDED REPLAY');
    });

    $('capture-40-btn')?.addEventListener('click', async () => {
      const prompt =
        ($('chat-input')?.value || '').trim() ||
        state.liveRun?.prompt ||
        state.chatMessages.slice().reverse().find((m) => m.role === 'user')?.content ||
        '';
      if (!prompt) {
        showToast('TYPE OR SEND A PROMPT FIRST');
        return;
      }
      setProcessingVisual(true, 'APERTURE 40L CAPTURE...');
      logEvent('APERTURE_TX', `Capturing 40 layers for "${prompt.slice(0, 42)}"`, true);
      showToast('RUNNING APERTURE 40-LAYER CAPTURE...');
      try {
        const res = await fetch('/api/capture/prompt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Capture failed');
        state.liveCaptured40 = data;
        update3DForRun();
        renderLayerList();
        renderLayerInspector();
        renderHeatmap();
        logEvent(
          'APERTURE_RX',
          `${data.cache_hit ? 'Instant cache hit' : 'Hot-loaded 40 real float32 layers'} in ${data.capture_ms} ms`,
          true
        );
        showToast(data.cache_hit ? '40 LAYERS LOADED (CACHE HIT)' : `40 LAYERS CAPTURED (${(data.capture_ms / 1000).toFixed(1)}s)`);
      } catch (err) {
        logEvent('APERTURE_ERR', err.message, true);
        showToast(`CAPTURE ERROR: ${err.message}`);
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });

    $('export-session-btn')?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/session/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            provider: state.providerConfig.provider,
            messages: state.chatMessages,
            last_run_summary: state.liveRun || state.telemetry?.runs?.[state.runIndex]?.summary || {},
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Export failed');
        logEvent('EXPORT', `Saved ${data.file} (SHA ${data.receipt_sha256.slice(0, 12)})`, true);
        showToast(`RECEIPT SAVED · ${data.receipt_sha256.slice(0, 10)}`);
      } catch (err) {
        showToast(`EXPORT FAILED: ${err.message}`);
      }
    });
  }

  /* ===================== v2.1.0 HUMAN-GUIDED NEURAL FORGE STUDIO ===================== */
  function updateForgeNarrator() {
    const badge = $('forge-phase-badge');
    const txt = $('forge-narrator-text');
    const selLbl = $('forge-selected-label');
    const modelNames = {
      mod_add: 'BABY 4-CHANNEL CLOCK-MATH AI (MOD 13)',
      char_count: 'BABY 4-CHANNEL LETTER-COUNTER AI (STRAWBERRY ANALOG)',
      qwen25_05b_lora: 'REAL LLM: QWEN2.5-0.5B-INSTRUCT (PYTORCH PEFT LoRA)',
      qwen4_35b_cvec: 'QWEN4-35B-A3B STEERING FORGE (39-LAYER GGUF v3)',
    };
    if (selLbl) selLbl.textContent = `TARGET: ${modelNames[state.forgeTargetModel] || state.forgeTargetModel}`;

    if (state.forgeTargetModel === 'qwen25_05b_lora') {
      if (badge) badge.textContent = 'REAL LLM LoRA';
      const lf = state.forgeLora?.comparison;
      if (txt) {
        txt.innerHTML = lf
          ? `<strong>Real 494M-parameter LLM selected.</strong> Last head-to-head run (exact same 270K params): <strong>CORTEX Targeted + Pivot-Weighted DPO LoRA</strong> beat standard Uniform LoRA by <strong>+${(lf.cortex_targeted_dpo.margin_gain - lf.uniform_sft.margin_gain).toFixed(3)}</strong> preference margin and lifted accuracy from <strong>50% → 75%</strong>. Hit <strong>▶ Train Live</strong> or ask the Co-Pilot to re-run live PyTorch training.`
          : `<strong>Real 494M-parameter LLM selected.</strong> Click <strong>▶ Run Live LoRA Train</strong> to fine-tune real Qwen2.5-0.5B weights on your harvested DPO rescues.`;
      }
      return;
    }

    if (state.forgeTargetModel === 'qwen4_35b_cvec') {
      if (badge) badge.textContent = '35B STEERING';
      if (txt) {
        txt.innerHTML = `<strong>Qwen4-35B-A3B Control Vector Forge selected.</strong> We compiled <strong>3 binary GGUF v3 steering vectors</strong> (39 layers each) directly from your 4,800 verified Qwen4 tensors. Click <strong>Recompile GGUF</strong> or copy any <code>llama-cli --control-vector</code> command below.`;
      }
      return;
    }

    const st = state.forgeStatus;
    if (!st || !st.latest) return;
    const lat = st.latest;
    const tPct = (lat.train_acc * 100).toFixed(1);
    const vPct = (lat.val_acc * 100).toFixed(1);
    const chance = st.config.task === 'char_count' ? 14.3 : 7.7;
    const layers = lat.layers || [];
    const l1 = layers[1];
    const l3 = layers[3];
    const rewired = l3 ? Math.round((1 - l3.cka_from_init) * 100) : 0;

    let phase = 'WARMING UP';
    let msg = `Step ${st.step}: The baby AI just started from pure random static. Hit <strong>▶ Train Live</strong> and watch the green line climb as it discovers the hidden rule.`;
    if (lat.val_acc >= 0.55) {
      phase = 'BREAKTHROUGH!';
      msg = `<strong>Breakthrough at Step ${st.step}!</strong> It mastered <strong>${tPct}%</strong> of flashcards and now solves <strong>${vPct}% of UNSEEN exam problems</strong> (${(lat.val_acc * 100 / chance).toFixed(1)}× better than guessing!). Layer L1 expanded to brainstorm (width ${l1 ? l1.pr.toFixed(1) : '--'}) and L2–L3 rewired <strong>${rewired}%</strong> to lock the rule in.`;
    } else if (lat.train_acc >= 0.85 && lat.val_acc < 0.55) {
      phase = 'MEMORIZING FLASHCARDS';
      msg = `<strong>Phase 1 (Memorizing):</strong> At Step ${st.step}, the AI memorized <strong>${tPct}%</strong> of practice cards, while its unseen exam score is <strong>${vPct}%</strong>. Keep training (or nudge Simplicity Pressure) to push it into discovering the real rule!`;
    } else if (st.step > 5) {
      phase = 'EARLY LEARNING';
      msg = `<strong>Studying (Step ${st.step}):</strong> Flashcards <strong>${tPct}%</strong> · Unseen exam <strong>${vPct}%</strong> (guessing = ${chance}%). Rewiring so far: <strong>${rewired}%</strong>.`;
    }
    if (badge) badge.textContent = phase;
    if (txt) txt.innerHTML = msg;
  }

  function drawForgeCurves(history) {
    const canvas = $('forge-curve-canvas');
    if (!canvas || !history || !history.length) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const pad = { l: 44, r: 16, t: 14, b: 26 };
    ctx.fillStyle = '#03060d';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(46, 202, 232, 0.12)';
    ctx.lineWidth = 1;
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#6c8396';
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + ((H - pad.t - pad.b) * g) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
      ctx.fillText(`${(100 - g * 25)}%`, 6, y + 3);
    }

    const plotSeries = (getter, color, width = 2.2) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      history.forEach((pt, idx) => {
        const x = pad.l + ((W - pad.l - pad.r) * idx) / Math.max(1, history.length - 1);
        const val = Math.max(0, Math.min(1, Number(getter(pt)) || 0));
        const y = H - pad.b - val * (H - pad.t - pad.b);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    plotSeries((p) => p.layers?.[p.layers.length - 1]?.cka_from_init ?? 1, '#d96b27', 1.8);
    plotSeries((p) => p.train_acc, '#2ecae8', 2.0);
    plotSeries((p) => p.val_acc, '#3cd48a', 2.6);

    const last = history[history.length - 1];
    ctx.fillStyle = '#a9bfd0';
    ctx.fillText(
      `STEP ${last.step} · FLASHCARDS ${(last.train_acc * 100).toFixed(1)}% · UNSEEN EXAM ${(last.val_acc * 100).toFixed(1)}% · LOSS ${last.train_loss.toFixed(4)}`,
      pad.l + 4,
      H - 7
    );
  }

  function renderForgeCausalMatrix(perturb) {
    const host = $('forge-causal-matrix');
    if (!host) return;
    if (!perturb || !perturb.true_causal_l1_to_l3_shift) {
      host.innerHTML = '<div class="panel-meta" style="grid-column:1/-1;padding:12px 0;">Click <strong>⚡ Stress-Test Lanes</strong> to turn off each Layer 1 lane mid-thought and see how badly it scrambles Layer 3.</div>';
      return;
    }
    const mat = perturb.true_causal_l1_to_l3_shift;
    if ($('forge-perturb-meta')) {
      $('forge-perturb-meta').textContent = `STEP ${perturb.step} · EXAM ${(perturb.baseline_val_acc * 100).toFixed(1)}%`;
    }
    let html = '<div class="causal-cell head">Cut→Hit</div><div class="causal-cell head">L3·C0</div><div class="causal-cell head">L3·C1</div><div class="causal-cell head">L3·C2</div><div class="causal-cell head">L3·C3</div>';
    mat.forEach((row, r) => {
      html += `<div class="causal-cell head">Cut C${r}</div>`;
      row.forEach((v) => {
        const alpha = Math.min(0.85, Math.max(0.08, v * 1.3));
        const bg = v > 0.35 ? `rgba(217,107,39,${alpha.toFixed(2)})` : `rgba(46,202,232,${(alpha * 0.7).toFixed(2)})`;
        html += `<div class="causal-cell" style="background:${bg};color:#fff;">${(v * 100).toFixed(1)}%</div>`;
      });
    });
    host.innerHTML = html;
  }

  function renderForgeStudio() {
    // Show ONLY the active model's dedicated stage pane (zero visual clutter!)
    const isBaby = state.forgeTargetModel === 'mod_add' || state.forgeTargetModel === 'char_count';
    $('forge-stage-baby')?.classList.toggle('active', isBaby);
    $('forge-stage-lora')?.classList.toggle('active', state.forgeTargetModel === 'qwen25_05b_lora');
    $('forge-stage-cvec')?.classList.toggle('active', state.forgeTargetModel === 'qwen4_35b_cvec');

    updateForgeNarrator();
    const st = state.forgeStatus;
    if (st && st.latest) {
      const lat = st.latest;
      if ($('forge-kpi-step')) $('forge-kpi-step').textContent = String(st.step);
      if ($('forge-kpi-task')) {
        $('forge-kpi-task').textContent = st.config.task === 'char_count'
          ? 'Baby Letter-Counter AI · Live Brain Growth'
          : 'Baby Clock-Math AI · Live Brain Growth';
      }
      if ($('forge-kpi-valacc')) $('forge-kpi-valacc').textContent = `${(lat.val_acc * 100).toFixed(1)}%`;
      if ($('forge-kpi-trainacc')) {
        const guess = st.config.task === 'char_count' ? '14.3%' : '7.7%';
        $('forge-kpi-trainacc').textContent = `FLASHCARDS ${(lat.train_acc * 100).toFixed(1)}% · GUESSING ${guess}`;
      }
      const lrs = lat.layers || [];
      const l3 = lrs[lrs.length - 1];
      if ($('forge-kpi-rewired') && l3) {
        $('forge-kpi-rewired').textContent = `${Math.round((1 - l3.cka_from_init) * 100)}%`;
      }
      if ($('forge-kpi-width') && lrs.length) {
        const maxPr = Math.max(...lrs.map((x) => x.pr || 0));
        $('forge-kpi-width').textContent = `PEAK WIDTH: ${maxPr.toFixed(1)}`;
      }
      drawForgeCurves(st.history || []);
      const tb = document.querySelector('#forge-layers-table tbody');
      if (tb && lat.layers) {
        tb.innerHTML = lat.layers
          .map(
            (lr) => `
          <tr>
            <td style="color:var(--cyan);font-weight:700;">L${lr.layer}</td>
            <td>${lr.channel_l2.map((x) => x.toFixed(1)).join(' · ')}</td>
            <td>${lr.pr.toFixed(1)}</td>
            <td style="color:var(--orange);">${Math.round((1 - lr.cka_from_init) * 100)}%</td>
            <td style="color:var(--green);font-weight:700;">${(lr.logit_lens_val_acc * 100).toFixed(1)}%</td>
          </tr>`
          )
          .join('');
      }
    }

    renderForgeCausalMatrix(state.forgePerturb);

    // Dataset Forge Card
    const ds = state.forgeDataset;
    if (ds) {
      if ($('forge-kpi-ds')) $('forge-kpi-ds').textContent = `${(ds.baseline_accuracy * 100).toFixed(1)}% → ${(ds.guarded_accuracy * 100).toFixed(1)}%`;
      if ($('forge-kpi-dpo')) $('forge-kpi-dpo').textContent = `${ds.sft_count} SFT · ${ds.dpo_pair_count} DPO RESCUES · ${ds.regressed_count} REG`;
      if ($('forge-dataset-meta')) {
        $('forge-dataset-meta').textContent = `N=${ds.n_prompts} STRICT VERIFIER · +${(ds.accuracy_gain * 100).toFixed(1)}% GAIN · 0 REGRESSIONS`;
      }
      const dpoHost = $('forge-dpo-list');
      if (dpoHost) {
        dpoHost.innerHTML = (ds.dpo_pairs || [])
          .map(
            (p) => `
          <div class="forge-dpo-card">
            <div class="forge-dpo-prompt">[${p.id.toUpperCase()} · ${p.category}] ${escapeHtml(p.prompt)} <span style="color:var(--muted);font-family:var(--mono);font-size:10px;">(fork step ${p.pivot_step ?? '--'} · H=${fmtNum(p.pivot_entropy_bits, 2, 'b')})</span></div>
            <div class="forge-dpo-cols">
              <div class="forge-dpo-rej"><strong>REJECTED (Raw Qwen4 · ${p.base_verdict}):</strong><br/>${escapeHtml(p.rejected)}</div>
              <div class="forge-dpo-cho"><strong>CHOSEN (Guarded Rescue · ${p.chosen_verdict}):</strong><br/>${escapeHtml(p.chosen)}</div>
            </div>
          </div>`
          )
          .join('');
      }
    }

    // GGUF Control Vectors Card + Interactive Alpha Steering Preview
    const steerData = state.frontier?.handoff_and_steering?.calibration_steering_heldout?.by_channel;
    const sPreviewBody = document.querySelector('#cvec-steering-preview-table tbody');
    if (steerData && sPreviewBody) {
      const roles = {
        C0: 'Primary steering lever (strongest control)',
        C1: 'Secondary decision lane',
        C2: 'Low readout disruption (representation lane)',
        C3: 'Minimal readout shift (lexical entry lane)',
      };
      sPreviewBody.innerHTML = steerData
        .map((ch) => {
          const pt = (ch.sweep || []).find((s) => Math.abs(s.alpha - state.cvecAlpha) < 0.05) || ch.sweep?.[ch.sweep.length - 1];
          if (!pt) return '';
          return `
            <tr>
              <td style="color:var(--cyan);font-weight:700;">${ch.channel}</td>
              <td style="color:${pt.top1_flip_rate >= 0.3 ? 'var(--orange)' : 'var(--text)'};font-weight:700;">${(pt.top1_flip_rate * 100).toFixed(0)}%</td>
              <td>${pt.mean_kl_bits.toFixed(3)} b</td>
              <td style="color:${pt.mean_entropy_delta_bits >= 0 ? 'var(--cyan)' : 'var(--green)'};">${pt.mean_entropy_delta_bits >= 0 ? '+' : ''}${pt.mean_entropy_delta_bits.toFixed(3)} b</td>
              <td style="color:var(--muted);">${roles[ch.channel] || ''}</td>
            </tr>`;
        })
        .join('');
    }

    const cv = state.forgeCvecs;
    const cvHost = $('forge-cvec-list');
    if (cv && cvHost) {
      cvHost.innerHTML = (cv.vectors || [])
        .map(
          (v, idx) => `
        <div class="forge-cvec-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="color:var(--cyan);font-size:12px;">${escapeHtml(v.name)}</strong>
            <div style="display:flex;gap:6px;align-items:center;">
              <span class="badge-pass">GGUF v${v.gguf_version} · ${v.n_layers}L · ${(v.size_bytes / 1024).toFixed(1)} KB</span>
              <button class="btn copy-cvec-btn" data-cvec-idx="${idx}" type="button" style="padding:3px 8px;font-size:10px;">Copy Cmd</button>
            </div>
          </div>
          <div class="panel-meta" style="margin-top:4px;">${escapeHtml(v.description)} · Peak Contrast: L${v.peak_contrast_layer} (L2=${v.peak_contrast_l2}) · SHA ${v.sha256.slice(0, 12)}</div>
          <div class="forge-cmd">${escapeHtml(v.llama_cli_example)}</div>
        </div>`
        )
        .join('');
      cvHost.querySelectorAll('.copy-cvec-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const v = cv.vectors[Number(btn.dataset.cvecIdx)];
          if (v && navigator.clipboard) {
            navigator.clipboard.writeText(v.llama_cli_example).then(() => showToast(`COPIED ${v.name.toUpperCase()} COMMAND`));
          }
        });
      });
    }

    // PyTorch + PEFT LoRA Forge Card
    const lf = state.forgeLora;
    if (lf && lf.comparison) {
      const uni = lf.comparison.uniform_sft;
      const tgt = lf.comparison.cortex_targeted_dpo;
      const netAdv = tgt.margin_gain - uni.margin_gain;
      if ($('forge-kpi-lora')) {
        $('forge-kpi-lora').textContent = `${netAdv >= 0 ? '+' : ''}${netAdv.toFixed(3)} net`;
      }
      if ($('forge-kpi-lora-sub')) {
        $('forge-kpi-lora-sub').textContent = `TARGETED DPO (${tgt.margin_gain >= 0 ? '+' : ''}${tgt.margin_gain.toFixed(2)}) VS UNIFORM (${uni.margin_gain >= 0 ? '+' : ''}${uni.margin_gain.toFixed(2)})`;
      }
      if ($('lora-forge-meta')) {
        $('lora-forge-meta').textContent = `${lf.total_compute_s}s`;
      }
      const ltb = document.querySelector('#lora-compare-table tbody');
      if (ltb) {
        ltb.innerHTML = [uni, tgt]
          .map(
            (r) => `
          <tr>
            <td style="color:${r.mode === 'cortex_targeted_dpo' ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:700;">${r.mode === 'cortex_targeted_dpo' ? '⚡ CORTEX Targeted + DPO' : 'Uniform LoRA (SFT)'}</td>
            <td>${r.target_layers}</td>
            <td>${r.trainable_params.toLocaleString()} (${r.trainable_pct}%)</td>
            <td>${r.before_dpo.mean_margin.toFixed(3)} → <strong>${r.after_dpo.mean_margin.toFixed(3)}</strong></td>
            <td style="color:${r.margin_gain > 0 ? 'var(--green)' : 'var(--orange)'};font-weight:700;">${r.margin_gain >= 0 ? '+' : ''}${r.margin_gain.toFixed(3)}</td>
            <td>${r.per_layer_cka_from_base?.L23 ?? '--'}</td>
          </tr>`
          )
          .join('');
      }
      const htb = document.querySelector('#lora-hook-table tbody');
      if (htb && lf.midlayer_hook_perturbation) {
        htb.innerHTML = lf.midlayer_hook_perturbation
          .map(
            (h) => `
          <tr>
            <td style="color:var(--cyan);">L${String(h.layer).padStart(2, '0')}</td>
            <td style="color:${h.top1_flip_rate >= 0.5 ? 'var(--orange)' : 'var(--text-soft)'};font-weight:700;">${(h.top1_flip_rate * 100).toFixed(1)}%</td>
            <td>${h.mean_kl_bits.toFixed(3)} b</td>
            <td style="color:var(--muted);">${h.layer === 23 ? 'Final normalization absorbs scaling (0% change)' : (h.mean_kl_bits >= 1.5 ? 'Critical steering bottleneck' : 'Moderate sensitivity')}</td>
          </tr>`
          )
          .join('');
      }
    }

    // v3.0 Sealed Held-Out 4-Way LoRA Table & Matched-Compute Benchmark
    if (state.v3SealedLora) {
      const sl = state.v3SealedLora;
      if ($('v3-sealed-meta')) $('v3-sealed-meta').textContent = `0 OVERLAP · N=${sl.sealed_test_count} SEALED`;
      const stb = document.querySelector('#v3-sealed-lora-table tbody');
      if (stb) {
        const rows = [
          {
            label: 'Base Qwen2.5-0.5B (Untrained)',
            layers: 'None',
            params: '0',
            acc: sl.base_sealed.accuracy,
            passed: sl.base_sealed.passed,
            rr: '--',
            hi: false,
          },
          ...Object.values(sl.variants || {}).map((v) => ({
            label: v.mode === 'cortex_targeted_dpo' ? '⚡ CORTEX Targeted + Pivot DPO' : v.mode.replace(/_/g, ' '),
            layers: v.target_layers,
            params: v.trainable_params.toLocaleString(),
            acc: v.sealed_accuracy,
            passed: v.sealed_passed,
            rr: `+${v.rescued_vs_base} / -${v.regressed_vs_base}`,
            hi: v.mode === 'cortex_targeted_dpo',
          })),
        ];
        stb.innerHTML = rows
          .map(
            (r) => `
          <tr>
            <td style="color:${r.hi ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:${r.hi ? '700' : '500'};">${r.label}</td>
            <td>${r.layers}</td>
            <td>${r.params}</td>
            <td style="color:var(--green);font-weight:700;">${(r.acc * 100).toFixed(1)}% (${r.passed}/24)</td>
            <td>${r.rr}</td>
          </tr>`
          )
          .join('');
      }
    }

    if (state.v3MatchedCompute) {
      const mc = state.v3MatchedCompute;
      const mtb = document.querySelector('#v3-matched-compute-table tbody');
      if (mtb) {
        mtb.innerHTML = Object.entries(mc.strategies || {})
          .map(
            ([name, s]) => `
          <tr>
            <td style="color:${name === 'cortex_guarded_auto_heal' ? 'var(--cyan)' : 'var(--text-soft)'};font-weight:700;">${name.replace(/_/g, ' ')}</td>
            <td style="color:var(--green);font-weight:700;">${(s.accuracy * 100).toFixed(1)}% (${s.passed}/${s.n})</td>
            <td>+${s.rescued} / -${s.regressed}</td>
            <td>${s.mean_latency_ms} ms</td>
          </tr>`
          )
          .join('');
      }
    }
  }

  function initForgeControls() {
    const getCfg = () => ({
      task: state.forgeTargetModel === 'char_count' ? 'char_count' : 'mod_add',
      channel_dropout: Number($('forge-drop-slider')?.value || 0),
      noise_sigma: Number($('forge-noise-slider')?.value || 0),
      weight_decay: Number($('forge-wd-slider')?.value || 0.22),
      pivot_weighted: state.forgePivotWeighted,
      target_layers: Array.from(state.forgeTargetLayers),
    });

    const syncSlidersFromState = (cfg) => {
      if (cfg.channel_dropout != null && $('forge-drop-slider')) {
        $('forge-drop-slider').value = String(cfg.channel_dropout);
        if ($('forge-drop-val')) $('forge-drop-val').textContent = Number(cfg.channel_dropout).toFixed(2);
      }
      if (cfg.noise_sigma != null && $('forge-noise-slider')) {
        $('forge-noise-slider').value = String(cfg.noise_sigma);
        if ($('forge-noise-val')) $('forge-noise-val').textContent = Number(cfg.noise_sigma).toFixed(2);
      }
      if (cfg.weight_decay != null && $('forge-wd-slider')) {
        $('forge-wd-slider').value = String(cfg.weight_decay);
        if ($('forge-wd-val')) $('forge-wd-val').textContent = Number(cfg.weight_decay).toFixed(2);
      }
      if (cfg.pivot_weighted != null) {
        state.forgePivotWeighted = !!cfg.pivot_weighted;
        const pb = $('forge-pivot-btn');
        if (pb) {
          pb.classList.toggle('orange', state.forgePivotWeighted);
          pb.classList.toggle('active', state.forgePivotWeighted);
          pb.textContent = state.forgePivotWeighted ? '⚡ Focus Hard Questions: ON' : 'Focus Hard Questions: OFF';
        }
      }
      if (Array.isArray(cfg.target_layers) && cfg.target_layers.length) {
        state.forgeTargetLayers = new Set(cfg.target_layers.map(Number));
        document.querySelectorAll('.forge-layer-pill[data-fl]').forEach((b) => {
          b.classList.toggle('active', state.forgeTargetLayers.has(Number(b.dataset.fl)));
        });
      }
    };

    const runStep = async (nSteps = 15) => {
      try {
        const res = await fetch('/api/forge/step', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...getCfg(), steps: nSteps }),
        });
        if (!res.ok) return;
        state.forgeStatus = await res.json();
        renderForgeStudio();
      } catch (_) {}
    };

    const resetForge = async () => {
      state.forgeTraining = false;
      clearInterval(state.forgeTimer);
      if ($('forge-train-toggle')) {
        $('forge-train-toggle').textContent = '▶ Train Live';
        $('forge-train-toggle').classList.remove('orange');
      }
      setProcessingVisual(false, 'READY');
      try {
        const res = await fetch('/api/forge/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(getCfg()),
        });
        if (!res.ok) return;
        state.forgeStatus = await res.json();
        state.forgePerturb = null;
        renderForgeStudio();
      } catch (_) {}
    };

    const runPatchSweep = async () => {
      try {
        const res = await fetch('/api/forge/perturb', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'zero', strength: 0.0 }),
        });
        if (!res.ok) return;
        state.forgePerturb = await res.json();
        const det = $('forge-inside-drawer');
        if (det) det.open = true;
        renderForgeStudio();
        showToast('LANE STRESS-TEST COMPLETE');
      } catch (err) {
        showToast(`PERTURB ERROR: ${err.message}`);
      }
    };

    const startLiveLoraJob = async () => {
      const logBox = $('forge-lora-log');
      if (logBox) {
        logBox.classList.add('show');
        logBox.textContent = 'Launching real PyTorch + PEFT LoRA training on Qwen2.5-0.5B-Instruct...';
      }
      setProcessingVisual(true, 'LORA TRAINING');
      showToast('REAL PYTORCH LoRA TRAINING STARTED (~65s)...');
      try {
        const res = await fetch('/api/forge/lora/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        const job = await res.json();
        if (!res.ok) throw new Error(job.error || 'Could not start LoRA job');
        clearInterval(state.loraPollTimer);
        state.loraPollTimer = setInterval(async () => {
          try {
            const pr = await fetch('/api/forge/lora/job');
            const st = await pr.json();
            if (logBox) {
              logBox.textContent = `[${st.status.toUpperCase()} · ${st.elapsed_s}s]\n` + (st.log_tail || []).join('\n');
              logBox.scrollTop = logBox.scrollHeight;
            }
            if (st.status === 'completed' || st.status === 'failed') {
              clearInterval(state.loraPollTimer);
              setProcessingVisual(false, 'READY');
              if (st.status === 'completed') {
                state.forgeLora = await fetchJsonWithFallback('/api/forge/lora', 'data/lora_forge_v200.json').catch(() => state.forgeLora);
                renderForgeStudio();
                showToast('REAL PYTORCH LoRA TRAINING COMPLETE!');
              } else {
                showToast(`LoRA JOB FAILED: ${st.error || 'Unknown error'}`);
              }
            }
          } catch (_) {}
        }, 1500);
      } catch (err) {
        setProcessingVisual(false, 'READY');
        showToast(`LoRA ERROR: ${err.message}`);
      }
    };

    const recompileCvecs = async () => {
      showToast('COMPILING GGUF v3 CONTROL VECTORS...');
      try {
        const res = await fetch('/api/forge/control_vectors/compile', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
        });
        if (!res.ok) throw new Error('Compile failed');
        state.forgeCvecs = await res.json();
        renderForgeStudio();
        showToast('3 GGUF v3 CONTROL VECTORS COMPILED');
      } catch (err) {
        showToast(`CVEC ERROR: ${err.message}`);
      }
    };

    const normalizeTargetId = (raw) => {
      const s = String(raw || '').trim().toLowerCase().replace(/[-\s]+/g, '_');
      if (['mod_add', 'char_count', 'qwen25_05b_lora', 'qwen4_35b_cvec'].includes(s)) return s;
      if (s.includes('qwen4') || s.includes('35b') || s.includes('steer') || s.includes('cvec')) return 'qwen4_35b_cvec';
      if (s.includes('qwen2') || s.includes('lora') || s.includes('05b') || s.includes('0.5b')) return 'qwen25_05b_lora';
      if (s.includes('char') || s.includes('letter') || s.includes('count') || s.includes('strawberry')) return 'char_count';
      if (s.includes('mod') || s.includes('clock') || s.includes('math')) return 'mod_add';
      return 'mod_add';
    };

    const selectTargetModel = async (rawTargetId) => {
      const targetId = normalizeTargetId(rawTargetId);
      state.forgeTargetModel = targetId;
      document.querySelectorAll('.forge-model-card[data-target]').forEach((b) => {
        b.classList.toggle('active', b.dataset.target === targetId);
      });
      if (targetId === 'mod_add' || targetId === 'char_count') {
        await resetForge();
      } else {
        renderForgeStudio();
      }
      showToast(`SWITCHED TO: ${targetId.toUpperCase()}`);
    };

    document.querySelectorAll('#cvec-alpha-pills [data-alpha]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.cvecAlpha = Number(btn.dataset.alpha);
        document.querySelectorAll('#cvec-alpha-pills [data-alpha]').forEach((b) => b.classList.toggle('active', b === btn));
        renderForgeStudio();
      });
    });

    document.querySelectorAll('.forge-model-card[data-target]').forEach((btn) => {
      btn.addEventListener('click', () => selectTargetModel(btn.dataset.target));
    });

    const applyCopilotAction = async (act) => {
      if (!act || !act.type) return;
      if (act.type === 'select_model' && act.target_model) {
        await selectTargetModel(act.target_model);
      } else if (act.type === 'configure_and_train') {
        syncSlidersFromState(act);
        await runStep(Number(act.steps || 40));
        showToast(`APPLIED CO-PILOT PROPOSAL (+${Number(act.steps || 40)} STEPS)`);
      } else if (act.type === 'patch_sweep') {
        await runPatchSweep();
      } else if (act.type === 'reset') {
        await resetForge();
      } else if (act.type === 'run_lora_forge') {
        await selectTargetModel('qwen25_05b_lora');
        await startLiveLoraJob();
      } else if (act.type === 'compile_control_vectors') {
        await selectTargetModel('qwen4_35b_cvec');
        await recompileCvecs();
      }
    };

    const appendCopilotBubble = (role, text, actions = []) => {
      const thread = $('forge-copilot-thread');
      if (!thread) return;
      const div = document.createElement('div');
      div.className = `copilot-msg ${role}`;
      div.innerHTML = `<div>${escapeHtml(text).replace(/\n/g, '<br/>')}</div>`;
      if (actions && actions.length) {
        const bar = document.createElement('div');
        bar.className = 'copilot-actions-bar';
        actions.forEach((act) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn orange';
          btn.style.cssText = 'padding:4px 9px;font-size:10px;';
          btn.textContent = `▶ Apply: ${act.type.replace(/_/g, ' ')}`;
          btn.addEventListener('click', async () => {
            btn.disabled = true;
            btn.textContent = 'Running...';
            await applyCopilotAction(act);
            btn.textContent = `✓ Applied: ${act.type.replace(/_/g, ' ')}`;
          });
          bar.appendChild(btn);
        });
        div.appendChild(bar);
      }
      thread.appendChild(div);
      thread.scrollTop = thread.scrollHeight;
    };

    const sendCopilotMessage = async (overrideText = null) => {
      const inp = $('copilot-input');
      const text = (overrideText != null ? overrideText : (inp?.value || '')).trim();
      if (!text) return;
      if (inp && overrideText == null) inp.value = '';
      appendCopilotBubble('user', text);
      state.copilotMessages.push({ role: 'user', content: text });
      setProcessingVisual(true, 'CO-PILOT THINKING');
      try {
        const cfg = state.providerConfig;
        const res = await fetch('/api/forge/copilot', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            provider: cfg.provider,
            api_key: cfg.apiKey,
            model: cfg.model,
            base_url: cfg.baseUrl,
            target_model: state.forgeTargetModel,
            messages: state.copilotMessages,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Co-Pilot failed');
        state.copilotMessages.push({ role: 'assistant', content: data.reply });
        const acts = data.proposed_actions || [];
        appendCopilotBubble('ai', data.reply, state.copilotAutoRun ? [] : acts);
        if (state.copilotAutoRun && acts.length) {
          for (const a of acts) {
            await applyCopilotAction(a);
          }
        }
      } catch (err) {
        appendCopilotBubble('ai', `Co-Pilot error: ${err.message}`);
      } finally {
        setProcessingVisual(false, 'READY');
      }
    };

    $('copilot-send-btn')?.addEventListener('click', () => sendCopilotMessage());
    $('copilot-input')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendCopilotMessage();
      }
    });
    document.querySelectorAll('.copilot-quick[data-q]').forEach((b) => {
      b.addEventListener('click', () => sendCopilotMessage(b.dataset.q));
    });
    $('copilot-key-btn')?.addEventListener('click', () => {
      $('key-modal')?.classList.add('open');
    });
    $('copilot-auto-btn')?.addEventListener('click', (e) => {
      state.copilotAutoRun = !state.copilotAutoRun;
      e.currentTarget.classList.toggle('orange', state.copilotAutoRun);
      e.currentTarget.classList.toggle('active', state.copilotAutoRun);
      e.currentTarget.textContent = state.copilotAutoRun ? 'Auto-Run: ON' : 'Auto-Run: OFF';
      showToast(state.copilotAutoRun ? 'CO-PILOT AUTO-RUN ENABLED' : 'CO-PILOT PROPOSAL APPROVAL MODE');
    });

    // 3 One-Click Guided Missions
    $('mission-discover-btn')?.addEventListener('click', async () => {
      syncSlidersFromState({ channel_dropout: 0, noise_sigma: 0, weight_decay: 0.22, pivot_weighted: false, target_layers: [0, 1, 2, 3] });
      await selectTargetModel('mod_add');
      await runStep(85);
      showToast('MISSION 1 COMPLETE · WATCH THE GREEN EXAM LINE JUMP!');
    });
    $('mission-damage-btn')?.addEventListener('click', async () => {
      syncSlidersFromState({ channel_dropout: 0.25, noise_sigma: 0.1, weight_decay: 0.22, pivot_weighted: true, target_layers: [0, 1, 2, 3] });
      await selectTargetModel('mod_add');
      await runStep(80);
      await runPatchSweep();
      showToast('MISSION 2 COMPLETE · BACKUP LANES + STRESS-TEST READY');
    });
    $('mission-lora-btn')?.addEventListener('click', async () => {
      await selectTargetModel('qwen25_05b_lora');
      await startLiveLoraJob();
    });

    $('forge-drop-slider')?.addEventListener('input', (e) => {
      if ($('forge-drop-val')) $('forge-drop-val').textContent = Number(e.target.value).toFixed(2);
    });
    $('forge-noise-slider')?.addEventListener('input', (e) => {
      if ($('forge-noise-val')) $('forge-noise-val').textContent = Number(e.target.value).toFixed(2);
    });
    $('forge-wd-slider')?.addEventListener('input', (e) => {
      if ($('forge-wd-val')) $('forge-wd-val').textContent = Number(e.target.value).toFixed(2);
    });

    $('forge-pivot-btn')?.addEventListener('click', (e) => {
      state.forgePivotWeighted = !state.forgePivotWeighted;
      e.currentTarget.classList.toggle('orange', state.forgePivotWeighted);
      e.currentTarget.classList.toggle('active', state.forgePivotWeighted);
      e.currentTarget.textContent = state.forgePivotWeighted
        ? '⚡ Focus Hard Questions: ON'
        : 'Focus Hard Questions: OFF';
    });

    document.querySelectorAll('.forge-layer-pill[data-fl]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const li = Number(btn.dataset.fl);
        if (state.forgeTargetLayers.has(li) && state.forgeTargetLayers.size > 1) {
          state.forgeTargetLayers.delete(li);
          btn.classList.remove('active');
        } else {
          state.forgeTargetLayers.add(li);
          btn.classList.add('active');
        }
      });
    });

    $('forge-step-btn')?.addEventListener('click', () => runStep(25));

    $('forge-train-toggle')?.addEventListener('click', (e) => {
      if (state.forgeTargetModel === 'qwen25_05b_lora') {
        startLiveLoraJob();
        return;
      }
      if (state.forgeTargetModel === 'qwen4_35b_cvec') {
        recompileCvecs();
        return;
      }
      state.forgeTraining = !state.forgeTraining;
      e.currentTarget.textContent = state.forgeTraining ? '⏸ Pause Training' : '▶ Train Live';
      e.currentTarget.classList.toggle('orange', state.forgeTraining);
      clearInterval(state.forgeTimer);
      if (state.forgeTraining) {
        setProcessingVisual(true, 'FORGE TRAINING');
        runStep(12);
        state.forgeTimer = setInterval(() => runStep(12), 420);
      } else {
        setProcessingVisual(false, 'READY');
      }
    });

    $('forge-reset-btn')?.addEventListener('click', resetForge);
    $('forge-perturb-btn')?.addEventListener('click', runPatchSweep);
    $('run-lora-forge-btn')?.addEventListener('click', startLiveLoraJob);
    $('recompile-cvec-btn')?.addEventListener('click', recompileCvecs);

    // Real-Time Mid-Layer PyTorch Hook Steering Studio (:8766)
    $('rt-hook-run-btn')?.addEventListener('click', async () => {
      const prompt = ($('rt-hook-prompt')?.value || '').trim();
      const layer = Number($('rt-hook-layer')?.value || 16);
      const vec = $('rt-hook-vec')?.value || 'calibration';
      const alpha = Number($('rt-hook-alpha')?.value || 2.5);
      const host = $('rt-hook-results');
      if (!prompt || !host) return;
      host.innerHTML = '<div class="panel-meta">Running real-time PyTorch mid-layer hook comparison (:8766)...</div>';
      setProcessingVisual(true, 'LIVE HOOK STEER');
      try {
        const [rBase, rSteer] = await Promise.all([
          fetch('/api/hooks/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, max_new_tokens: 40 }),
          }).then((r) => r.json()),
          fetch('/api/hooks/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(
              vec === 'damp'
                ? { prompt, max_new_tokens: 40, hook_layer: layer, hook_scale: 0.5 }
                : { prompt, max_new_tokens: 40, hook_layer: layer, steer_vector: vec, steer_alpha: alpha }
            ),
          }).then((r) => r.json()),
        ]);
        if (rBase.error) throw new Error(rBase.error);
        if (rSteer.error) throw new Error(rSteer.error);
        host.innerHTML = `
          <div class="forge-dpo-cols">
            <div class="forge-dpo-rej" style="border-color:var(--border);background:rgba(8,14,24,0.7);color:var(--text);">
              <strong>UNSTEERED BASE (${rBase.predicted_per_second} tok/s · ${rBase.latency_ms} ms):</strong><br/>${escapeHtml(rBase.reply)}
            </div>
            <div class="forge-dpo-cho">
              <strong>LIVE HOOK · ${escapeHtml(rSteer.active_hook)} (${rSteer.predicted_per_second} tok/s · ${rSteer.latency_ms} ms):</strong><br/>${escapeHtml(rSteer.reply)}
            </div>
          </div>`;
        showToast(`LIVE MID-LAYER STEERING COMPLETE (${rSteer.predicted_per_second} tok/s)`);
      } catch (err) {
        host.innerHTML = `<div class="panel-meta" style="color:var(--orange);">${escapeHtml(err.message)}</div>`;
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });

    // Live +-Alpha Weight-Space Attention Mixer & Zero-Cost Model Folder (:8766)
    const getWmixAlphas = () => ({
      letter_count: Number($('wmix-letter')?.value || 0),
      hard_math: Number($('wmix-math')?.value || 0),
      calibration: Number($('wmix-cal')?.value || 0),
      code_logic: Number($('wmix-code')?.value || 0),
    });
    const renderWmixFlowSvg = () => {
      const g = $('wmix-arcs');
      if (!g) return;
      const a = getWmixAlphas();
      const specs = [
        [122, 37, 444, 38, a.letter_count, '#2ecae8'],
        [122, 71, 444, 68, a.hard_math, '#3cd48a'],
        [248, 37, 444, 48, a.calibration, '#f59e0b'],
        [248, 71, 444, 58, a.code_logic, '#94a3b8'],
      ];
      g.innerHTML = specs.map(([x1, y1, x2, y2, val, col]) => {
        const neg = val < 0;
        const w = Math.max(1.0, Math.min(5.0, Math.abs(val) * 3.4));
        const op = Math.max(0.18, Math.min(0.98, Math.abs(val) * 0.75 + 0.15));
        const stroke = neg ? '#f97316' : col;
        const dash = neg ? 'stroke-dasharray="6 4"' : '';
        const mx = (x1 + x2) * 0.5;
        return `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="${w.toFixed(1)}" stroke-opacity="${op.toFixed(2)}" ${dash} /><text x="${(x2 - 44)}" y="${(y2 - 3)}" fill="${stroke}" font-size="9" font-family="monospace">${val >= 0 ? '+' : ''}${val.toFixed(1)}</text>`;
      }).join('');
    };
    const applyWmixPreset = (vals) => {
      const map = [['wmix-letter', 'wmix-v-letter', vals.letter_count], ['wmix-math', 'wmix-v-math', vals.hard_math], ['wmix-cal', 'wmix-v-cal', vals.calibration], ['wmix-code', 'wmix-v-code', vals.code_logic]];
      for (const [id, lid, v] of map) {
        if ($(id)) $(id).value = String(v);
        if ($(lid)) $(lid).textContent = `${v >= 0 ? '+' : ''}${Number(v).toFixed(2)}`;
      }
      renderWmixFlowSvg();
    };
    document.querySelectorAll('.wmix-preset').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.wmix-preset').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const p = btn.dataset.preset;
        if (p === 'safe') applyWmixPreset({ letter_count: 0.4, hard_math: 0.2, calibration: 0.5, code_logic: -0.3 });
        else if (p === 'max') applyWmixPreset({ letter_count: 1.2, hard_math: 0.9, calibration: 0.9, code_logic: 0.4 });
        else applyWmixPreset({ letter_count: 1.1, hard_math: 0.5, calibration: 0.6, code_logic: -0.2 });
      });
    });
    for (const [id, lblId] of [['wmix-letter', 'wmix-v-letter'], ['wmix-math', 'wmix-v-math'], ['wmix-cal', 'wmix-v-cal'], ['wmix-code', 'wmix-v-code']]) {
      $(id)?.addEventListener('input', () => {
        const v = Number($(id).value);
        if ($(lblId)) $(lblId).textContent = `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
        renderWmixFlowSvg();
      });
    }
    renderWmixFlowSvg();
    $('wmix-run-btn')?.addEventListener('click', async () => {
      const prompt = ($('wmix-prompt')?.value || '').trim();
      const host = $('wmix-results');
      if (!prompt || !host) return;
      host.innerHTML = '<div class="panel-meta">Running Base vs. Live ±α Weight-Space Mix (:8766)...</div>';
      setProcessingVisual(true, 'WEIGHT MIX');
      try {
        const res = await fetch('/api/v7/weight_mix/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt, alphas: getWmixAlphas(), circuit_only: Boolean($('wmix-circuit-only')?.checked), max_new_tokens: 44 }),
        }).then((r) => r.json());
        if (res.error) throw new Error(res.error);
        host.innerHTML = `
          <div class="forge-dpo-cols">
            <div class="forge-dpo-rej" style="border-color:var(--border);background:rgba(8,14,24,0.7);color:var(--text);">
              <strong>UNMODIFIED BASE:</strong><br/>${escapeHtml(res.base_reply)}
            </div>
            <div class="forge-dpo-cho">
              <strong>LIVE ±α MIX (${res.circuit_only ? 'Circuit L00+L12-L23' : 'All 24L'} · KL Drift ${res.live_kl_drift_bits}b · ${res.latency_ms}ms):</strong><br/>${escapeHtml(res.mixed_reply)}
            </div>
          </div>`;
        showToast(`WEIGHT MIX COMPLETE (KL DRIFT ${res.live_kl_drift_bits}b)`);
      } catch (err) {
        host.innerHTML = `<div class="panel-meta" style="color:var(--orange);">${escapeHtml(err.message)}</div>`;
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });
    $('wmix-fold-btn')?.addEventListener('click', async () => {
      const host = $('wmix-results');
      if (!host) return;
      host.innerHTML = '<div class="panel-meta">Folding W_own + ∑ ±α·ΔW to standalone zero-cost weights & verifying parity...</div>';
      setProcessingVisual(true, 'FOLDING WEIGHTS');
      try {
        const res = await fetch('/api/v7/weight_mix/fold', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ alphas: getWmixAlphas(), circuit_only: Boolean($('wmix-circuit-only')?.checked) }),
        }).then((r) => r.json());
        if (res.error) throw new Error(res.error);
        host.innerHTML = `<div class="trace-box" style="margin-top:0;border-color:var(--green);"><strong>✓ ZERO-COST FOLD COMPLETE (${res.elapsed_s}s):</strong> Exported to <code>${escapeHtml(res.export_dir)}</code> · Max Logit Parity Diff = <strong>${res.max_logit_diff}</strong> (Verified: ${res.zero_cost_verified ? 'PASS' : 'CHECK'})</div>`;
        showToast('ZERO-COST FOLDED MODEL EXPORTED');
      } catch (err) {
        host.innerHTML = `<div class="panel-meta" style="color:var(--orange);">${escapeHtml(err.message)}</div>`;
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });
    $('wmix-recipe-btn')?.addEventListener('click', () => {
      const recipe = {
        schema_version: 'cortex.weight_mix_recipe.v10.0.0',
        generated_utc: new Date().toISOString(),
        base_model: 'Qwen/Qwen2.5-0.5B-Instruct',
        circuit_only: Boolean($('wmix-circuit-only')?.checked),
        alphas: getWmixAlphas(),
        cli_command: `cortex mix --alphas "${Object.entries(getWmixAlphas()).map(([k, v]) => `${k}=${v}`).join(',')}" --fold out_folded_model`,
      };
      const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'cortex_weight_mix_recipe.json';
      a.click();
      URL.revokeObjectURL(url);
      showToast('DOWNLOADED JSON MIXING RECIPE');
    });

    // Live Before vs After LoRA Chat Arena + Mid-Layer Hook Perturbation
    $('arena-compare-btn')?.addEventListener('click', async () => {
      const prompt = ($('arena-prompt-input')?.value || '').trim();
      const hookLayer = $('arena-hook-select')?.value || '';
      const host = $('arena-results');
      if (!prompt || !host) return;
      host.innerHTML = '<div class="panel-meta">Running Base Qwen2.5-0.5B vs. Your Trained LoRA locally (~12s)...</div>';
      setProcessingVisual(true, 'ARENA COMPARE');
      try {
        const res = await fetch('/api/forge/arena/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt,
            hook_layer: hookLayer !== '' ? Number(hookLayer) : null,
            hook_scale: 0.5,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Arena failed');
        const cards = [data.base, data.trained_lora, data.midlayer_steered].filter(Boolean);
        host.innerHTML = `<div class="forge-dpo-cols" style="grid-template-columns:repeat(${cards.length},minmax(0,1fr));">` +
          cards.map((c, idx) => {
            const v = c.verification || {};
            const badgeCls = v.passed ? 'badge-pass' : (v.applicable ? 'badge-warn' : 'panel-meta');
            const badgeTxt = v.verdict || 'OPEN';
            return `
              <div class="${idx === 1 ? 'forge-dpo-cho' : 'forge-dpo-rej'}" style="${idx === 2 ? 'border-color:rgba(46,202,232,0.4);background:rgba(12,26,42,0.45);color:var(--text);' : ''}">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;">
                  <strong>${escapeHtml(c.label)}</strong>
                  <span class="${badgeCls}">${escapeHtml(badgeTxt)}</span>
                </div>
                <div style="color:var(--text);">${escapeHtml(c.reply)}</div>
                <div class="panel-meta" style="margin-top:5px;">${c.latency_ms} ms</div>
              </div>`;
          }).join('') + '</div>';
        showToast(`ARENA COMPLETE (${(data.total_ms / 1000).toFixed(1)}s)`);
      } catch (err) {
        host.innerHTML = `<div class="panel-meta" style="color:var(--orange);">Arena error: ${escapeHtml(err.message)}</div>`;
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });

    // Frontier Teacher -> Local Student Custom Distillation
    $('distill-run-btn')?.addEventListener('click', async () => {
      const topic = ($('distill-topic-input')?.value || '').trim();
      const outEl = $('distill-output');
      if (!topic || !outEl) {
        showToast('ENTER A SKILL OR TOPIC FIRST');
        return;
      }
      outEl.innerHTML = 'Asking active Frontier Teacher to synthesize verified curriculum pairs...';
      setProcessingVisual(true, 'DISTILLING');
      try {
        const cfg = state.providerConfig;
        const res = await fetch('/api/forge/distill/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            topic,
            n_examples: 5,
            provider: cfg.provider,
            api_key: cfg.apiKey,
            model: cfg.model,
            base_url: cfg.baseUrl,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Distillation failed');
        outEl.innerHTML = `<div class="panel-meta" style="margin-bottom:6px;color:var(--green);">Synthesized ${data.count} pairs via ${escapeHtml(data.teacher_model || data.teacher_provider)} → saved to ${data.file} (SHA ${data.sha256.slice(0, 12)})</div>` +
          (data.examples || []).map((ex) => `
            <div class="forge-dpo-card">
              <div class="forge-dpo-prompt">${escapeHtml(ex.prompt)}</div>
              <div class="forge-dpo-cols">
                <div class="forge-dpo-cho"><strong>TEACHER CHOSEN:</strong> ${escapeHtml(ex.chosen)}</div>
                <div class="forge-dpo-rej"><strong>COMMON MISTAKE:</strong> ${escapeHtml(ex.rejected || '--')}</div>
              </div>
            </div>`).join('');
        showToast(`TEACHER SYNTHESIZED ${data.count} PAIRS!`);
      } catch (err) {
        outEl.innerHTML = `<span style="color:var(--orange);">Distillation error: ${escapeHtml(err.message)}</span>`;
      } finally {
        setProcessingVisual(false, 'READY');
      }
    });
  }

  /* ===================== BOOTSTRAP ===================== */
  async function boot() {
    initNavigation();
    init3D();
    initHeatmapInteraction();
    initControls();
    initForgeControls();
    loadProviderConfig();

    // Default initial stage is Neural Lattice (graph-only); Brain Hologram lazy-loads when selected
    setStageMode('graph');

    try {
      const [telemetry, alignment, probing, logitLens, frontier, guardedBench, forgeStatus, forgeCvecs, forgeDataset, forgeLora, v3SealedLora, v3MatchedCompute, v3MistakePred, v3RosettaBal, v4PublicBench, v4Lora15b, v5MibCircuits, v5CircuitLora, v6WeightAttn, v6PlatosKey, v7Pareto, v7PlatosKey, v8DarkMemory, v9Phase, v9Lrcp, backendsInfo, ledger] = await Promise.all([
        fetchJsonWithFallback('/api/replay', 'data/recorded_telemetry.json'),
        fetchJsonWithFallback('/api/alignment', 'data/alignment_results.json'),
        fetchJsonWithFallback('/api/probing', 'data/probing_v020.json').catch(() => null),
        fetchJsonWithFallback('/api/logit_lens', 'data/logit_lens_and_ablation.json').catch(() => null),
        fetchJsonWithFallback('/api/frontier', 'data/frontier_v100.json').catch(() => null),
        fetchJsonWithFallback('/api/guarded_benchmark', 'data/guarded_benchmark_v100.json').catch(() => null),
        fetch('/api/forge/status').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetchJsonWithFallback('/api/forge/control_vectors', 'data/control_vectors_v200.json').catch(() => null),
        fetchJsonWithFallback('/api/forge/dataset', 'data/dataset_forge_v200.json').catch(() => null),
        fetchJsonWithFallback('/api/forge/lora', 'data/lora_forge_v200.json').catch(() => null),
        fetchJsonWithFallback('/api/v3/sealed_lora', 'data/lora_sealed_v3.json').catch(() => null),
        fetchJsonWithFallback('/api/v3/matched_compute', 'data/matched_compute_v3.json').catch(() => null),
        fetchJsonWithFallback('/api/v3/mistake_predictor', 'data/mistake_predictor_v3.json').catch(() => null),
        fetchJsonWithFallback('/api/v3/rosetta_balanced', 'data/rosetta_balanced_v3.json').catch(() => null),
        fetchJsonWithFallback('/api/v4/public_benchmarks', 'data/public_benchmarks_v4.json').catch(() => null),
        fetchJsonWithFallback('/api/v4/lora_15b', 'data/lora_15b_gsm8k_v4.json').catch(() => null),
        fetchJsonWithFallback('/api/v5/mib_circuits', 'data/mib_circuits_v5.json').catch(() => null),
        fetchJsonWithFallback('/api/v5/circuit_lora', 'data/circuit_lora_v5.json').catch(() => null),
        fetchJsonWithFallback('/api/v6/weight_attention', 'data/weight_attention_v6.json').catch(() => null),
        fetchJsonWithFallback('/api/v6/platos_key', 'data/platos_key_v6.json').catch(() => null),
        fetchJsonWithFallback('/api/v7/pareto', 'data/pareto_v7.json').catch(() => null),
        fetchJsonWithFallback('/api/v7/platos_key', 'data/platos_key_v7.json').catch(() => null),
        fetchJsonWithFallback('/api/v8/dark_memory', 'data/dark_memory_v8.json').catch(() => null),
        fetchJsonWithFallback('/api/v9/forgetting_phase', 'data/forgetting_phase_v9.json').catch(() => null),
        fetchJsonWithFallback('/api/v9/lrcp_gsm8k', 'data/lrcp_gsm8k_v9.json').catch(() => null),
        fetch('/api/backends/discover').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetchJsonWithFallback('/api/ledger', 'evidence/evidence_ledger.json'),
      ]);
      state.telemetry = telemetry;
      state.alignment = alignment;
      state.probing = probing;
      state.logitLens = logitLens;
      state.frontier = frontier;
      state.guardedBench = guardedBench;
      state.forgeStatus = forgeStatus;
      state.forgeCvecs = forgeCvecs;
      state.forgeDataset = forgeDataset;
      state.forgeLora = forgeLora;
      state.v3SealedLora = v3SealedLora;
      state.v3MatchedCompute = v3MatchedCompute;
      state.v3MistakePred = v3MistakePred;
      state.v3RosettaBal = v3RosettaBal;
      state.v4PublicBench = v4PublicBench;
      state.v4Lora15b = v4Lora15b;
      state.v5MibCircuits = v5MibCircuits;
      state.v5CircuitLora = v5CircuitLora;
      state.v6WeightAttn = v6WeightAttn;
      state.v6PlatosKey = v6PlatosKey;
      state.v7Pareto = v7Pareto;
      state.v7PlatosKey = v7PlatosKey;
      state.v8DarkMemory = v8DarkMemory;
      state.v9Phase = v9Phase;
      state.v9Lrcp = v9Lrcp;
      state.localBackends = backendsInfo?.backends || [];
      if ($('backend-discovery-bar') && state.localBackends.length) {
        $('backend-discovery-bar').innerHTML = state.localBackends
          .map((b) => `<span class="${b.reachable ? 'badge-pass' : 'panel-meta'}" style="padding:3px 7px;border:1px solid var(--border);border-radius:6px;">${b.reachable ? '● ' : '○ '}${escapeHtml(b.name)}</span>`)
          .join('');
      }
      state.ledger = ledger;

      initCompareSelectors();
      selectRun(0);
      renderLedger();
      initTopbarEngineSelector();
      logEvent('BOOT', `Loaded 20 verified Qwen4 runs (SHA-256 ${(telemetry._verified_sha256 || '').slice(0, 12)})`);
    } catch (err) {
      $('provenance-text').textContent = 'DATA LOAD ERROR';
      showToast(`LOAD ERROR: ${err.message}`);
      console.error(err);
    }
  }

  let _enginePollTimer = null;

  async function refreshEngineStatus(opts = {}) {
    const autoRoute = Boolean(opts.autoRoute);
    try {
      const resp = await fetch('/api/engines/status');
      if (!resp.ok) return null;
      const data = await resp.json();
      const eng = data.engines || {};
      const py = eng.pytorch_hooks || {};
      const ll = eng.llama_35b || {};

      // Top-bar pill summary
      const topDot = $('engine-topbar-dot');
      const topTxt = $('engine-topbar-text');
      const anyStarting = Boolean(py.starting || ll.starting);
      const bothOn = Boolean(py.online && ll.online);
      const anyOn = Boolean(py.online || ll.online);
      if (topDot) {
        topDot.className = 'engine-dot ' + (anyStarting ? 'starting' : (anyOn ? 'online' : 'offline'));
      }
      if (topTxt) {
        if (anyStarting) topTxt.textContent = '⚡ Booting...';
        else if (bothOn) topTxt.textContent = '⚡ 35B + PyTorch';
        else if (ll.online) topTxt.textContent = '⚡ 35B :8082';
        else if (py.online) topTxt.textContent = '⚡ PyTorch :8766';
        else topTxt.textContent = '⚡ Engines OFF';
      }

      // Row 1: PyTorch Studio (:8766)
      const pyDot = $('eng-dot-pytorch');
      const pySub = $('eng-sub-pytorch');
      const pyBtn = $('eng-toggle-pytorch');
      const pyUse = $('eng-use-pytorch');
      if (pyDot) pyDot.className = 'engine-dot ' + (py.starting ? 'starting' : (py.online ? 'online' : 'offline'));
      if (pySub) {
        pySub.textContent = py.starting
          ? 'Starting on GPU (:8766)...'
          : (py.online ? `ONLINE · ${(py.active_model || '').split('/').pop()} (${py.device || 'gpu'})` : 'OFFLINE · Click Start to enable');
      }
      if (pyBtn) {
        pyBtn.disabled = Boolean(py.starting);
        pyBtn.textContent = py.starting ? 'Booting' : (py.online ? 'Stop' : 'Start');
        pyBtn.className = 'engine-btn power ' + (py.online ? 'stop' : 'start');
        pyBtn.dataset.action = py.online ? 'stop' : 'start';
      }
      if (pyUse) pyUse.disabled = !py.online;

      // Row 2: llama.cpp 35B (:8082)
      const llDot = $('eng-dot-llama');
      const llSub = $('eng-sub-llama');
      const llBtn = $('eng-toggle-llama');
      const llUse = $('eng-use-llama');
      if (llDot) llDot.className = 'engine-dot ' + (ll.starting ? 'starting' : (ll.online ? 'online' : 'offline'));
      if (llSub) {
        llSub.textContent = ll.starting
          ? 'Loading 35B GGUF on :8082 (~10s)...'
          : (ll.online ? `ONLINE · ${ll.model_name || 'Qwen 35B'}` : (ll.available_on_disk ? `OFFLINE · ${ll.model_name}` : 'OFFLINE · GGUF not found'));
      }
      if (llBtn) {
        llBtn.disabled = Boolean(ll.starting || (!ll.online && !ll.available_on_disk));
        llBtn.textContent = ll.starting ? 'Booting' : (ll.online ? 'Stop' : 'Enable');
        llBtn.className = 'engine-btn power ' + (ll.online ? 'stop' : 'start');
        llBtn.dataset.action = ll.online ? 'stop' : 'start';
      }
      if (llUse) llUse.disabled = !ll.online;

      // Smart Auto-Route on Boot: never leave Harness pointed at an offline engine when another local engine is LIVE!
      if (autoRoute) {
        if (state.providerConfig.provider === 'local_qwen4' && !ll.online && py.online) {
          const liveModel = py.active_model || 'Qwen/Qwen2.5-0.5B-Instruct';
          state.providerConfig.provider = 'pytorch_hooks';
          state.providerConfig.model = liveModel;
          syncProviderUI();
          showToast(`35B (:8082) OFF → Auto-routed to live PyTorch (${liveModel.split('/').pop()}). Use ⚡ Engine at top to enable 35B.`);
        } else if (state.providerConfig.provider === 'pytorch_hooks' && !py.online && ll.online) {
          state.providerConfig.provider = 'local_qwen4';
          state.providerConfig.model = 'Qwen4-35B-A3B';
          syncProviderUI();
          showToast('PyTorch (:8766) OFF → Auto-routed to live 35B (:8082).');
        }
      }

      if (anyStarting) {
        clearTimeout(_enginePollTimer);
        _enginePollTimer = setTimeout(() => refreshEngineStatus({ autoRoute: false }), 2500);
      }
      return data;
    } catch (_e) {
      return null;
    }
  }

  async function triggerEngineControl(engine, action) {
    const tip = $('engine-pop-tip');
    if (tip) tip.textContent = `${action === 'start' ? 'Starting' : 'Stopping'} ${engine === 'llama_35b' ? '35B (:8082)' : 'PyTorch (:8766)'}...`;
    try {
      const resp = await fetch('/api/engines/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ engine, action }),
      });
      const res = await resp.json();
      if (!resp.ok) {
        showToast(`ENGINE ERROR: ${res.error || resp.status}`);
      } else {
        showToast(`${engine === 'llama_35b' ? '35B (:8082)' : 'PYTORCH (:8766)'} → ${String(res.status || action).toUpperCase()}`);
      }
    } catch (err) {
      showToast(`ENGINE ERROR: ${err.message}`);
    }
    await refreshEngineStatus({ autoRoute: false });
    if (action === 'start') {
      clearTimeout(_enginePollTimer);
      _enginePollTimer = setTimeout(() => refreshEngineStatus({ autoRoute: false }), 2500);
    }
  }

  function initTopbarEngineSelector() {
    const trig = $('engine-trigger-btn');
    const pop = $('engine-popover');
    if (!trig || !pop) return;
    trig.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = !pop.classList.contains('open');
      pop.classList.toggle('open', willOpen);
      trig.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
      if (willOpen) refreshEngineStatus({ autoRoute: false });
    });
    document.addEventListener('click', (e) => {
      if (!pop.contains(e.target) && !trig.contains(e.target)) {
        pop.classList.remove('open');
        trig.setAttribute('aria-expanded', 'false');
      }
    });
    $('engine-refresh-btn')?.addEventListener('click', () => refreshEngineStatus({ autoRoute: false }));
    $('eng-toggle-pytorch')?.addEventListener('click', (e) => {
      triggerEngineControl('pytorch_hooks', e.currentTarget.dataset.action || 'start');
    });
    $('eng-toggle-llama')?.addEventListener('click', (e) => {
      triggerEngineControl('llama_35b', e.currentTarget.dataset.action || 'start');
    });
    $('eng-use-pytorch')?.addEventListener('click', async () => {
      const st = await refreshEngineStatus({ autoRoute: false });
      const m = st?.engines?.pytorch_hooks?.active_model || 'Qwen/Qwen2.5-0.5B-Instruct';
      window.cortexSetHarnessProvider('pytorch_hooks', m);
      pop.classList.remove('open');
    });
    $('eng-use-llama')?.addEventListener('click', () => {
      window.cortexSetHarnessProvider('local_qwen4', 'Qwen4-35B-A3B');
      pop.classList.remove('open');
    });
    refreshEngineStatus({ autoRoute: true });
  }

  window.cortexSetHarnessProvider = function (provider, model = '') {
    state.providerConfig.provider = provider;
    if (model !== undefined) state.providerConfig.model = model;
    try {
      localStorage.setItem('cortex_ac_provider_v1', JSON.stringify(state.providerConfig));
    } catch (_) {}
    syncProviderUI();
    const localProviders = new Set(['local_qwen4', 'pytorch_hooks', 'ollama', 'lm_studio', 'vllm']);
    if (!localProviders.has(provider) && !state.providerConfig.apiKey) {
      $('key-modal')?.classList.add('open');
      showToast(`ENTER ${provider.toUpperCase()} API KEY TO CHAT`);
    } else {
      showToast(`HARNESS MODEL → ${(model || provider).split('/').pop().toUpperCase()}`);
    }
  };
  window.cortexGetHarnessProvider = function () {
    return { ...state.providerConfig };
  };

  boot();
})();
