# CORTEX Neural Interface

Browser-local 3D brain viewer. A real anatomical atlas is loaded as named meshes; functional regions are mapped onto those meshes and inspected through a HUD.

This is an educational visualization. It is not a neural simulator, not a medical device, and not for clinical use.

![CORTEX neural interface concept](reference-concept.jpeg)

**Build 05** · single-file app (`index.html`) · [Three.js r137](https://threejs.org/) · [MIT](LICENSE)

## What it does

- Loads the open [Brain Project](https://github.com/itayinbarr/brainproject) `brain.glb` atlas (~4.4 MB, Draco-compressed).
- Registers each mesh from atlas metadata (`label`, `category`, `side`) instead of drawing ellipsoids or lobe primitives.
- Maps eleven functional regions onto the named anatomy. Selection paints the matching tissue green and keeps cortical folds visible.
- Isolates a region, splits hemispheres, and fades cortex so internal structures (hippocampus, amygdala, thalamus) can be seen.
- Constrains the WebGL stage between a region rail and a HUD card. Bloom is off so surface detail is not washed out.

The HUD load / coherence / latency bars and interlink tags are authored presentation values. They are not measured physiology or tractography.

## Regions

| Rail | Atlas mapping |
| --- | --- |
| Prefrontal Cortex | Frontal gyri / pole / orbitofrontal, excluding motor and Broca |
| Motor Cortex | Precentral / paracentral / primary motor |
| Somatosensory Cortex | Postcentral / primary somatosensory |
| Parietal Association | Parietal lobe, angular, supramarginal, precuneus |
| Visual Cortex | Occipital / calcarine / cuneus / lingual |
| Auditory Cortex | Heschl, superior temporal, planum temporale |
| Language Production | Left pars opercularis / triangularis / inferior frontal |
| Hippocampal System | Hippocampus, parahippocampus, dentate, subiculum |
| Amygdala Complex | Amygdala |
| Cerebellum | Cerebellar meshes |
| Thalamic Relay | Thalamus / diencephalon |

Arteries, veins, cranial nerves, meninges, and tracts are registered from the atlas and then hidden so the operator view stays on core tissue.

## Quick start

Internet is required. Three.js, the Draco decoder, and the atlas GLB are fetched at runtime (jsDelivr first, GitHub raw as fallback).

**Windows**

```text
Launch-CyberBrain.cmd
```

**macOS / Linux**

```bash
chmod +x Launch-CyberBrain.sh
./Launch-CyberBrain.sh
```

The launcher starts a local static server on `http://localhost:8765` and opens the viewer. Python 3 is used when present. If Python is missing on Windows, `index.html` is opened directly.

A local server is more reliable than `file://` because browsers restrict WebGL loaders and CDN fetches from disk.

## Controls

| Input | Action |
| --- | --- |
| Drag | Rotate |
| Wheel | Zoom |
| Right-drag | Pan |
| Click anatomy | Activate the mapped region, or show the atlas label |
| Region rail | Activate and focus |
| Focus Region | Frame the selected meshes |
| Recenter Core | Return to the default camera |
| Auto Spin / `Space` | Orbit on/off |
| Wireframe / `W` | Mesh edges |
| X-Ray / `X` | Expose internal anatomy |
| Isolate / `I` | Dim everything except the selection |
| Both / Left / Right hemi · `B` `L` `H` | Hemisphere filter |
| Scan FX / `S` | Scanner rings and star field |
| Pulse Audio | Short selection tone |
| Reset / `R` | Camera home |
| `1`–`9`, `0` | Regions 1–10 |
| `Esc` | Clear selection |

## Runtime

| Piece | Source |
| --- | --- |
| App | `index.html` (HTML + CSS + JS, no build step) |
| Renderer | Three.js `0.137.5` via jsDelivr |
| Loaders | `OrbitControls`, `GLTFLoader`, `DRACOLoader` |
| Draco decoder | `https://www.gstatic.com/draco/versioned/decoders/1.5.7/` |
| Atlas | `brain.glb` from [itayinbarr/brainproject](https://github.com/itayinbarr/brainproject) |

If jsDelivr or GitHub is blocked, the viewer shows **Anatomical mesh could not load**. Allow those domains, or run the launcher and refresh.

Layout is a full HUD above 780px and a stacked mobile layout below that.

## Repository

```text
index.html                 Viewer (scene, mapping, HUD, controls)
Launch-CyberBrain.cmd      Windows entry
Launch-CyberBrain.ps1      Local Python server on :8765
Launch-CyberBrain.sh       macOS / Linux launcher
reference-concept.jpeg     Interface reference still
NOTICE-ASSET-LICENSE.md    Atlas license notice
LICENSE                    MIT, application code
```

## Attribution and license

**Application code** is MIT. See [LICENSE](LICENSE). Copyright (c) 2026 James Jackson.

**Anatomy asset** is not owned by this repository. It is loaded at runtime from the Brain Project, built from Z-Anatomy / BodyParts3D and related open atlas data.

- 3D anatomy: **CC BY-SA 4.0**
- Attribution: © Z-Anatomy contributors and BodyParts3D / DBCLS
- Educational visualization only

Full notice: [NOTICE-ASSET-LICENSE.md](NOTICE-ASSET-LICENSE.md).
