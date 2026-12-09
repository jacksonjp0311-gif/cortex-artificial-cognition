(() => {
  'use strict';

  const REGION_DATA = [
    { id: 'prefrontal', name: 'Prefrontal Cortex', subtitle: 'EXECUTIVE CONTROL & WORKING MEMORY', description: 'Coordinates planning, working memory, inhibition, and goal-directed behavior. Highlighted mesh follows real frontal cortical geometry.', links: ['motor', 'broca', 'hippocampus', 'amygdala'] },
    { id: 'motor', name: 'Motor Cortex', subtitle: 'VOLUNTARY MOTION CONTROL', description: 'Precentral and paracentral cortical territories coordinating voluntary motor commands.', links: ['prefrontal', 'somatosensory', 'cerebellum'] },
    { id: 'somatosensory', name: 'Somatosensory Cortex', subtitle: 'TOUCH & BODY-STATE MAPPING', description: 'Postcentral cortical territories mapping tactile, proprioceptive, and body-position signals.', links: ['motor', 'parietal', 'thalamic'] },
    { id: 'parietal', name: 'Parietal Association', subtitle: 'SPATIAL INTEGRATION & ATTENTION', description: 'Integrates multi-sensory spatial awareness, attention, and coordinate frames.', links: ['somatosensory', 'visual', 'prefrontal'] },
    { id: 'visual', name: 'Visual Cortex', subtitle: 'VISION & PATTERN EXTRACTION', description: 'Occipital cortical territories processing visual orientation, motion, color, and hierarchical features.', links: ['parietal', 'hippocampus', 'prefrontal'] },
    { id: 'auditory', name: 'Auditory Cortex', subtitle: 'SOUND & TEMPORAL ANALYSIS', description: 'Superior and transverse temporal territories decoding pitch, rhythm, and temporal acoustic structure.', links: ['broca', 'hippocampus', 'prefrontal'] },
    { id: 'broca', name: 'Language Production', subtitle: 'SPEECH PLANNING & SYMBOLIC OUTPUT', description: 'Left inferior frontal territories organizing expressive symbolic sequencing and speech planning.', links: ['prefrontal', 'auditory', 'motor'] },
    { id: 'hippocampus', name: 'Hippocampal System', subtitle: 'MEMORY ENCODING & CONTEXT', description: 'Hippocampal and parahippocampal structures binding contextual and episodic memory traces.', links: ['prefrontal', 'visual', 'auditory', 'amygdala'], internal: true },
    { id: 'amygdala', name: 'Amygdala Complex', subtitle: 'SALIENCE & RELEVANCE TAGGING', description: 'Deep amygdalar nuclei tagging salience and modulating memory consolidation priority.', links: ['prefrontal', 'hippocampus', 'thalamic'], internal: true },
    { id: 'cerebellum', name: 'Cerebellum', subtitle: 'TIMING, PREDICTION & ERROR CORRECTION', description: 'Dense cerebellar circuitry fine-tuning motor timing, prediction, and forward-model error correction.', links: ['motor', 'somatosensory', 'prefrontal'] },
    { id: 'thalamic', name: 'Thalamic Relay', subtitle: 'SENSORY ROUTING & GATING', description: 'Thalamic nuclei gating and routing distributed sensory and cortical loop signals.', links: ['somatosensory', 'amygdala', 'prefrontal'], internal: true },
  ];

  const regionById = Object.fromEntries(REGION_DATA.map((r) => [r.id, r]));
  const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const has = (s, parts) => parts.some((p) => s.includes(p));

  function matchRegion(id, m) {
    const text = `${norm(m.label)} ${norm(m.region)}`;
    const motor = has(text, ['precentral gyrus', 'precentral lobule', 'paracentral lobule', 'primary motor']);
    const sensory = has(text, ['postcentral gyrus', 'postcentral sulcus', 'primary somatosensory']);
    const language = m.side === 'left' && has(text, ['pars opercularis', 'pars triangularis', 'inferior frontal gyrus', 'broca']);
    switch (id) {
      case 'motor': return m.cat === 'cortex' && motor;
      case 'somatosensory': return m.cat === 'cortex' && sensory;
      case 'broca': return m.cat === 'cortex' && language;
      case 'prefrontal': return m.cat === 'cortex' && has(text, ['frontal lobe', 'frontal gyrus', 'frontal pole', 'orbitofrontal', 'orbital gyrus']) && !motor && !language;
      case 'parietal': return m.cat === 'cortex' && has(text, ['parietal lobe', 'angular gyrus', 'supramarginal gyrus', 'precuneus']) && !sensory;
      case 'visual': return m.cat === 'cortex' && has(text, ['occipital lobe', 'calcarine', 'cuneus', 'lingual gyrus', 'occipital gyrus', 'visual cortex']);
      case 'auditory': return m.cat === 'cortex' && has(text, ['transverse temporal', 'heschl', 'superior temporal gyrus', 'planum temporale', 'auditory']);
      case 'hippocampus': return has(text, ['hippocamp', 'parahippocamp', 'dentate gyrus', 'subiculum']);
      case 'amygdala': return has(text, ['amygdal']);
      case 'cerebellum': return m.cat === 'cerebellum' || has(text, ['cerebellum', 'cerebellar']);
      case 'thalamic': return has(text, ['thalam']) || (m.cat === 'diencephalon' && has(text, ['diencephalon']));
      default: return false;
    }
  }

  function inferRegion(m) {
    const order = ['amygdala', 'hippocampus', 'motor', 'somatosensory', 'broca', 'visual', 'auditory', 'cerebellum', 'thalamic', 'prefrontal', 'parietal'];
    for (const id of order) if (matchRegion(id, m)) return id;
    const t = norm(`${m.label} ${m.region}`);
    if (t.includes('frontal')) return 'prefrontal';
    if (t.includes('parietal')) return 'parietal';
    if (t.includes('occipital')) return 'visual';
    if (t.includes('temporal')) return 'auditory';
    return null;
  }

  const MODEL_URLS = [
    'https://cdn.jsdelivr.net/gh/itayinbarr/brainproject@main/brain-atlas/models/brain.glb',
    'https://raw.githubusercontent.com/itayinbarr/brainproject/main/brain-atlas/models/brain.glb',
  ];

  class IntegratedBrainAtlas {
    constructor(opts) {
      this.stageEl = opts.stageEl;
      this.regionListEl = opts.regionListEl || null;
      this.infoEl = opts.infoEl || null;
      this.statusEl = opts.statusEl || null;
      this.onToast = opts.onToast || (() => {});
      this.initialized = false;
      this.modelReady = false;
      this.meshes = [];
      this.selected = null;
      this.selectedMeshes = [];
      this.wire = false;
      this.xray = false;
      this.isolate = false;
      this.hemi = 'both';
      this.spin = true;
      this.scanFx = true;
      this.visualMode = 'hologram'; // hologram | xray | thermal | wire
      this.cameraTween = null;
      this.scanPhase = 0;
      this.surfaceArcs = [];
      this.arcPulses = [];
      this.energyBoost = 0;
      this.lastEntropy = 0.5;
    }

    init() {
      if (this.initialized) {
        this.resize();
        return;
      }
      const T = window.THREE;
      if (!T || !T.OrbitControls || !T.GLTFLoader || !T.DRACOLoader || !this.stageEl) {
        if (this.statusEl) this.statusEl.textContent = '3D LOADERS UNAVAILABLE';
        return;
      }
      this.initialized = true;

      this.scene = new T.Scene();
      this.scene.fog = new T.FogExp2(0x020307, 0.038);

      const w = this.stageEl.clientWidth || 420;
      const h = this.stageEl.clientHeight || 420;
      this.camera = new T.PerspectiveCamera(40, w / h, 0.05, 100);
      this.camera.position.set(4.1, 1.15, 6.2);

      this.renderer = new T.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
      this.renderer.setClearColor(0x020307, 1);
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      this.renderer.outputEncoding = T.sRGBEncoding;
      this.renderer.toneMapping = T.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.12;
      this.renderer.setSize(w, h, false);
      this.renderer.domElement.style.width = '100%';
      this.renderer.domElement.style.height = '100%';
      this.stageEl.appendChild(this.renderer.domElement);

      this.controls = new T.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.055;
      this.controls.minDistance = 3.2;
      this.controls.maxDistance = 13.5;
      this.controls.target.set(0, -0.08, 0);
      this.controls.autoRotate = this.spin;
      this.controls.autoRotateSpeed = 0.52;

      // High-contrast obsidian / cyan / orange lighting rig
      this.scene.add(new T.HemisphereLight(0x8be9ff, 0x060b14, 0.65));
      const key = new T.DirectionalLight(0xeefaff, 1.15);
      key.position.set(5, 7, 8);
      this.scene.add(key);
      const cyanRim = new T.DirectionalLight(0x36e5ff, 0.85);
      cyanRim.position.set(-6, 2, 5);
      this.scene.add(cyanRim);
      const orangeRim = new T.DirectionalLight(0xff7b2e, 0.88);
      orangeRim.position.set(-4, 3, -7);
      this.scene.add(orangeRim);
      const under = new T.PointLight(0x1f8fff, 0.75, 16);
      under.position.set(0, -4.5, 2.5);
      this.scene.add(under);

      this.root = new T.Group();
      this.scene.add(this.root);
      this.model = new T.Group();
      this.root.add(this.model);

      // Precision holographic grid
      const grid = new T.GridHelper(22, 22, 0x16425b, 0x08131e);
      grid.position.y = -2.65;
      grid.material.transparent = true;
      grid.material.opacity = 0.28;
      this.scene.add(grid);

      // Volumetric starfield + neural field dust
      const pts = [];
      for (let i = 0; i < 420; i++) {
        const r = 6.5 + Math.random() * 14;
        const a = Math.random() * Math.PI * 2;
        const u = Math.random() * 2 - 1;
        pts.push(r * Math.sqrt(1 - u * u) * Math.cos(a), r * u * 0.65, r * Math.sqrt(1 - u * u) * Math.sin(a));
      }
      const pg = new T.BufferGeometry();
      pg.setAttribute('position', new T.Float32BufferAttribute(pts, 3));
      this.starField = new T.Points(
        pg,
        new T.PointsMaterial({ color: 0x36e5ff, size: 0.032, transparent: true, opacity: 0.42, depthWrite: false })
      );
      this.scene.add(this.starField);

      // Dual counter-rotating precision gyroscope rings + animated holographic axial scan ring
      this.fxGroup = new T.Group();
      this.root.add(this.fxGroup);
      this.ringCyan = new T.Mesh(
        new T.TorusGeometry(2.95, 0.011, 8, 160),
        new T.MeshBasicMaterial({ color: 0x36e5ff, transparent: true, opacity: 0.28, blending: T.AdditiveBlending, depthWrite: false })
      );
      this.ringCyan.rotation.x = Math.PI / 2 + 0.14;
      this.fxGroup.add(this.ringCyan);

      this.ringOrange = new T.Mesh(
        new T.TorusGeometry(3.26, 0.011, 8, 160),
        new T.MeshBasicMaterial({ color: 0xff7b2e, transparent: true, opacity: 0.24, blending: T.AdditiveBlending, depthWrite: false })
      );
      this.ringOrange.rotation.x = Math.PI / 2 - 0.18;
      this.ringOrange.rotation.z = 0.45;
      this.fxGroup.add(this.ringOrange);

      // Animated axial scanner ring sweeping through the cortex
      this.scanRing = new T.Mesh(
        new T.TorusGeometry(2.45, 0.018, 10, 128),
        new T.MeshBasicMaterial({ color: 0x36e5ff, transparent: true, opacity: 0.36, blending: T.AdditiveBlending, depthWrite: false })
      );
      this.scanRing.rotation.x = Math.PI / 2;
      this.fxGroup.add(this.scanRing);

      // Volumetric subcortical core aura (global entropy/speed visual mirror — unmapped)
      this.coreGlow = new T.Mesh(
        new T.SphereGeometry(0.62, 24, 24),
        new T.MeshBasicMaterial({
          color: 0x36e5ff,
          transparent: true,
          opacity: 0.14,
          blending: T.AdditiveBlending,
          depthWrite: false,
        })
      );
      this.fxGroup.add(this.coreGlow);

      // 18 luminous 3D cortical surface Bezier arcs + traveling energy pulse nodes
      const arcPulseGeo = new T.SphereGeometry(0.055, 10, 10);
      for (let i = 0; i < 18; i++) {
        const a1 = (i / 18) * Math.PI * 2;
        const a2 = a1 + 0.9 + (i % 3) * 0.45;
        const elev1 = ((i % 5) - 2) * 0.45;
        const elev2 = (((i + 2) % 5) - 2) * 0.45;
        const rIn = 1.92;
        const rOut = 2.48 + (i % 3) * 0.14;
        const p0 = new T.Vector3(Math.cos(a1) * rIn, elev1, Math.sin(a1) * rIn);
        const p3 = new T.Vector3(Math.cos(a2) * rIn, elev2, Math.sin(a2) * rIn);
        const midAngle = (a1 + a2) * 0.5;
        const p1 = new T.Vector3(Math.cos(a1 + 0.25) * rOut, elev1 + 0.55, Math.sin(a1 + 0.25) * rOut);
        const p2 = new T.Vector3(Math.cos(midAngle + 0.15) * rOut, elev2 + 0.55, Math.sin(midAngle + 0.15) * rOut);

        const curve = new T.CubicBezierCurve3(p0, p1, p2, p3);
        const pts = curve.getPoints(36);
        const lineGeo = new T.BufferGeometry().setFromPoints(pts);
        const isOrange = i % 3 === 0;
        const lineMat = new T.LineBasicMaterial({
          color: isOrange ? 0xff7b2e : 0x36e5ff,
          transparent: true,
          opacity: 0.12,
          blending: T.AdditiveBlending,
          depthWrite: false,
        });
        const line = new T.Line(lineGeo, lineMat);
        this.fxGroup.add(line);
        this.surfaceArcs.push({ line, mat: lineMat, baseColor: isOrange ? 0xff7b2e : 0x36e5ff });

        const pMat = new T.MeshBasicMaterial({
          color: isOrange ? 0xffa666 : 0x7ef5ff,
          transparent: true,
          opacity: 0.55,
          blending: T.AdditiveBlending,
          depthWrite: false,
        });
        const pMesh = new T.Mesh(arcPulseGeo, pMat);
        this.fxGroup.add(pMesh);
        this.arcPulses.push({
          mesh: pMesh,
          mat: pMat,
          curve,
          t: (i / 18) % 1,
          speed: 0.0045 + (i % 4) * 0.0014,
        });
      }

      // Raycasting on click
      this.raycaster = new T.Raycaster();
      this.pointer = new T.Vector2();
      let downX = 0, downY = 0;
      this.renderer.domElement.addEventListener('pointerdown', (e) => {
        downX = e.clientX;
        downY = e.clientY;
      });
      this.renderer.domElement.addEventListener('pointerup', (e) => {
        if (!this.modelReady || Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        this.raycaster.setFromCamera(this.pointer, this.camera);
        const visibleMeshes = this.meshes.filter((m) => m.visible && m.material.opacity > 0.12);
        const hits = this.raycaster.intersectObjects(visibleMeshes, false);
        if (hits.length > 0) {
          const meta = hits[0].object.userData.meta;
          const rid = inferRegion(meta);
          if (rid) this.selectRegion(rid, false);
          else this.onToast(`ATLAS STRUCTURE: ${meta.label.toUpperCase()}`);
        }
      });

      this.renderRegionList();
      this.loadModel(0);
      window.addEventListener('resize', () => this.resize());
      this.animate();
    }

    extractMeta(o) {
      let ex = o.userData || {};
      if (ex.bx_cat == null && o.parent) ex = o.parent.userData || ex;
      return {
        id: ex.bx_id ?? null,
        cat: ex.bx_cat || 'other',
        side: ex.bx_side || 'median',
        label: ex.bx_label || o.name || 'Anatomical structure',
        region: ex.bx_region || '',
        core: ex.bx_core === 1 || ex.bx_core === true,
      };
    }

    colorFor(m) {
      const T = window.THREE;
      if (m.cat === 'cortex') {
        if (m.side === 'left') return new T.Color(0x117fa3);
        if (m.side === 'right') return new T.Color(0x27578a);
        return new T.Color(0x1e749b);
      }
      if (m.cat === 'cerebellum') return new T.Color(0x3a6494);
      if (m.cat === 'brainstem') return new T.Color(0x1f6d8c);
      if (m.cat === 'deep_grey' || m.cat === 'diencephalon') return new T.Color(0x36b7d9);
      return new T.Color(0x285675);
    }

    loadModel(index = 0) {
      const T = window.THREE;
      if (this.statusEl) {
        this.statusEl.textContent = index ? 'LOADING ATLAS (FALLBACK)...' : 'STREAMING REAL 3D ATLAS (4.4 MB)...';
      }
      const draco = new T.DRACOLoader();
      draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
      const loader = new T.GLTFLoader();
      loader.setDRACOLoader(draco);
      loader.load(
        MODEL_URLS[index],
        (gltf) => {
          this.model.add(gltf.scene);
          gltf.scene.updateMatrixWorld(true);
          const coreBox = new T.Box3();
          let hasCore = false;
          gltf.scene.traverse((o) => {
            if (!o.isMesh) return;
            const m = this.extractMeta(o);
            if (m.core) {
              coreBox.expandByObject(o);
              hasCore = true;
            }
          });
          if (!hasCore) coreBox.setFromObject(gltf.scene);
          const center = coreBox.getCenter(new T.Vector3());
          gltf.scene.position.sub(center);
          const radius = coreBox.getBoundingSphere(new T.Sphere()).radius || 1;
          this.model.scale.setScalar(2.45 / radius);
          this.model.rotation.y = Math.PI;

          gltf.scene.traverse((o) => {
            if (!o.isMesh) return;
            const m = this.extractMeta(o);
            const base = this.colorFor(m);
            const mat = new T.MeshPhysicalMaterial({
              color: base.clone(),
              emissive: base.clone().multiplyScalar(0.18),
              roughness: 0.42,
              metalness: 0.14,
              clearcoat: 0.35,
              clearcoatRoughness: 0.35,
              transparent: true,
              opacity: 0.01,
              side: T.FrontSide,
              depthWrite: true,
            });
            o.material = mat;
            o.userData = {
              meta: m,
              baseColor: base.clone(),
              targetColor: base.clone(),
              targetOpacity: 0,
              targetVisible: true,
            };
            this.meshes.push(o);
          });

          this.modelReady = true;
          this.applyVisualState();
          if (this.statusEl) this.statusEl.textContent = `ATLAS READY · ${this.meshes.length} MESHES (UNMAPPED REF)`;
          this.selectRegion('prefrontal', false);
        },
        undefined,
        () => {
          if (index + 1 < MODEL_URLS.length) this.loadModel(index + 1);
          else if (this.statusEl) this.statusEl.textContent = 'ATLAS OFFLINE (CDN UNREACHABLE)';
        }
      );
    }

    applyVisualState() {
      if (!this.modelReady) return;
      const T = window.THREE;
      const hiddenCats = new Set(['arteries', 'veins_sinuses', 'cranial_nerves', 'meninges_dura', 'tracts']);
      const internalCats = new Set(['white_matter', 'deep_grey', 'diencephalon', 'ventricles']);
      const activeInternal = this.selected && this.selected.internal;
      const highlightColor = new T.Color(0xff7b2e);
      const thermalLow = new T.Color(0x0c4c72);
      const thermalHigh = new T.Color(0xff7b2e);

      for (const mesh of this.meshes) {
        const m = mesh.userData.meta;
        const matched = this.selected && matchRegion(this.selected.id, m);
        const hemiVisible = this.hemi === 'both' || m.side === 'median' || m.side === this.hemi;
        let visible = !hiddenCats.has(m.cat) && hemiVisible;
        let opacity = 0;
        const isXray = this.xray || this.visualMode === 'xray';
        const isWire = this.wire || this.visualMode === 'wire';

        if (m.cat === 'cortex') opacity = isXray || activeInternal ? 0.22 : (this.visualMode === 'hologram' ? 0.78 : 0.88);
        else if (m.cat === 'cerebellum') opacity = 0.88;
        else if (m.cat === 'brainstem') opacity = 0.84;
        else if (internalCats.has(m.cat)) opacity = isXray ? 0.34 : 0;
        else opacity = 0.12;

        if (this.isolate && this.selected) {
          if (matched) {
            visible = hemiVisible;
            opacity = 1;
          } else if (m.cat === 'cortex' || m.cat === 'cerebellum' || m.cat === 'brainstem') {
            opacity = 0.06;
          } else {
            visible = false;
            opacity = 0;
          }
        }
        if (matched) {
          visible = true;
          opacity = 1;
        }
        if (!hemiVisible && !matched) {
          visible = false;
          opacity = 0;
        }

        let targetCol = mesh.userData.baseColor;
        if (this.visualMode === 'thermal') {
          const yMix = Math.max(0, Math.min(1, (mesh.position.y + 1.5) / 3.0));
          targetCol = thermalLow.clone().lerp(thermalHigh, yMix);
        }
        if (matched) targetCol = highlightColor;

        mesh.userData.targetColor.copy(targetCol);
        mesh.userData.targetOpacity = opacity;
        mesh.userData.targetVisible = visible;
        mesh.visible = visible || mesh.material.opacity > 0.01;
        mesh.material.wireframe = isWire;
        mesh.material.depthWrite = opacity > 0.35;
      }
      if (this.fxGroup) this.fxGroup.visible = this.scanFx;
      if (this.starField) this.starField.visible = this.scanFx;
    }

    renderRegionList() {
      if (!this.regionListEl) return;
      this.regionListEl.innerHTML = '';
      REGION_DATA.forEach((r, i) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'layer-btn';
        btn.dataset.rid = r.id;
        btn.innerHTML = `<div style="display:flex;justify-content:space-between;gap:6px;"><span style="color:var(--cyan)">${String(i + 1).padStart(2, '0')}</span><span>${r.name}</span></div>`;
        btn.addEventListener('click', () => this.selectRegion(r.id, true));
        this.regionListEl.appendChild(btn);
      });
    }

    selectRegion(id, focus = false) {
      const d = regionById[id];
      if (!d) return;
      this.selected = d;
      this.selectedMeshes = this.meshes.filter((m) => matchRegion(id, m.userData.meta));
      this.applyVisualState();

      if (this.regionListEl) {
        this.regionListEl.querySelectorAll('.layer-btn').forEach((b) => {
          b.classList.toggle('active', b.dataset.rid === id);
        });
      }
      if (this.infoEl) {
        this.infoEl.innerHTML = `
          <div style="color:var(--orange);font:10px/1 var(--mono);letter-spacing:0.15em;margin-bottom:6px;">EDUCATIONAL ANATOMICAL LOCK · UNMAPPED TO QWEN4</div>
          <div style="font-size:18px;font-weight:700;margin-bottom:4px;">${d.name}</div>
          <div style="color:var(--cyan);font:10px/1.3 var(--mono);margin-bottom:10px;">${d.subtitle} · ${this.selectedMeshes.length} MESHES</div>
          <p style="margin:0 0 12px;color:#9eb8ca;font-size:12px;line-height:1.55;">${d.description}</p>
          <div class="trace-box">
            <strong>Epistemic Boundary:</strong> Biological anatomy shown strictly as an educational reference (Z-Anatomy / BodyParts3D CC BY-SA 4.0). No Qwen4 layer or activation is mapped to this structure.
          </div>
        `;
      }
      if (focus && this.selectedMeshes.length) this.focusSelected();
    }

    focusSelected() {
      const T = window.THREE;
      if (!this.selectedMeshes.length) return;
      const box = new T.Box3();
      this.selectedMeshes.forEach((m) => box.expandByObject(m));
      const c = box.getCenter(new T.Vector3());
      const r = box.getBoundingSphere(new T.Sphere()).radius;
      const dir = this.camera.position.clone().sub(this.controls.target).normalize();
      this.cameraTween = {
        start: performance.now(),
        duration: 700,
        fromPos: this.camera.position.clone(),
        toPos: c.clone().add(dir.multiplyScalar(Math.max(3.2, r * 3.0 + 1.1))),
        fromTarget: this.controls.target.clone(),
        toTarget: c,
      };
    }

    resetView() {
      const T = window.THREE;
      this.cameraTween = {
        start: performance.now(),
        duration: 750,
        fromPos: this.camera.position.clone(),
        toPos: new T.Vector3(4.1, 1.15, 6.2),
        fromTarget: this.controls.target.clone(),
        toTarget: new T.Vector3(0, -0.08, 0),
      };
    }

    toggleWire() { this.wire = !this.wire; this.applyVisualState(); return this.wire; }
    toggleXray() { this.xray = !this.xray; this.applyVisualState(); return this.xray; }
    toggleIsolate() { this.isolate = !this.isolate; this.applyVisualState(); return this.isolate; }
    toggleSpin() { this.spin = !this.spin; if (this.controls) this.controls.autoRotate = this.spin; return this.spin; }
    toggleScanFx() { this.scanFx = !this.scanFx; this.applyVisualState(); return this.scanFx; }
    setHemi(mode) { this.hemi = mode; this.applyVisualState(); }
    setVisualMode(mode) {
      this.visualMode = mode;
      this.xray = mode === 'xray';
      this.wire = mode === 'wire';
      this.applyVisualState();
    }
    setProcessing(active) { this.processing = !!active; }
    triggerTokenPulse(entropyBits = 0.5) {
      this.energyBoost = Math.min(1.8, this.energyBoost + 0.65);
      this.lastEntropy = Math.max(0, Math.min(3.5, Number(entropyBits) || 0));
    }

    resize() {
      if (!this.initialized || !this.stageEl || !this.renderer || !this.camera) return;
      const w = this.stageEl.clientWidth || 320;
      const h = this.stageEl.clientHeight || 320;
      if (w < 10 || h < 10) return;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    }

    animate() {
      requestAnimationFrame(() => this.animate());
      if (!this.renderer || !this.scene || !this.camera) return;

      // Smoothly interpolate mesh colors & opacities
      for (const mesh of this.meshes) {
        mesh.material.color.lerp(mesh.userData.targetColor, 0.14);
        mesh.material.emissive.lerp(mesh.userData.targetColor.clone().multiplyScalar(0.22), 0.14);
        mesh.material.opacity += (mesh.userData.targetOpacity - mesh.material.opacity) * 0.14;
        if (!mesh.userData.targetVisible && mesh.material.opacity < 0.015) {
          mesh.visible = false;
        }
      }

      // Camera tween
      if (this.cameraTween) {
        const t = Math.min(1, (performance.now() - this.cameraTween.start) / this.cameraTween.duration);
        const ease = 1 - Math.pow(1 - t, 3);
        this.camera.position.lerpVectors(this.cameraTween.fromPos, this.cameraTween.toPos, ease);
        this.controls.target.lerpVectors(this.cameraTween.fromTarget, this.cameraTween.toTarget, ease);
        if (t >= 1) this.cameraTween = null;
      }

      // Advanced scanner FX + cortical Bezier neural arcs (global entropy/speed visual mirror)
      this.energyBoost = Math.max(0, this.energyBoost * 0.94 - 0.004);
      const activeFactor = (this.processing ? 1.0 : 0.0) + this.energyBoost;
      if (this.scanFx && this.ringCyan && this.ringOrange && this.scanRing) {
        const mult = 1.0 + activeFactor * 2.8;
        const highEnt = this.lastEntropy > 1.5;
        this.scanPhase += 0.014 * mult;
        this.ringCyan.rotation.z += 0.004 * mult;
        this.ringOrange.rotation.z -= 0.0035 * mult;
        this.scanRing.position.y = Math.sin(this.scanPhase) * 1.65;
        this.scanRing.material.color.setHex(activeFactor > 0.25 && highEnt ? 0xff7b2e : 0x36e5ff);
        this.scanRing.material.opacity = Math.min(0.85, 0.32 + activeFactor * 0.32);
        const rScale = 0.72 + Math.cos(this.scanPhase) * 0.28;
        this.scanRing.scale.setScalar(rScale);

        if (this.coreGlow) {
          const coreScale = 0.85 + Math.sin(this.scanPhase * 1.6) * 0.12 + activeFactor * 0.35;
          this.coreGlow.scale.setScalar(coreScale);
          this.coreGlow.material.color.setHex(highEnt && activeFactor > 0.2 ? 0xff7b2e : 0x36e5ff);
          this.coreGlow.material.opacity = Math.min(0.55, 0.12 + activeFactor * 0.22);
        }

        for (const arc of this.surfaceArcs) {
          arc.mat.opacity = Math.min(0.68, 0.1 + activeFactor * 0.32);
        }
        for (const p of this.arcPulses) {
          p.t = (p.t + p.speed * mult) % 1;
          p.mesh.position.copy(p.curve.getPointAt(p.t));
          p.mesh.scale.setScalar(0.85 + activeFactor * 0.65);
          p.mat.opacity = Math.min(1.0, 0.45 + activeFactor * 0.45);
        }
      }

      if (this.controls) this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }
  }

  window.IntegratedBrainAtlas = IntegratedBrainAtlas;
})();
