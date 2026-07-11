# CORTEX // Anatomical Cybernetic Brain Simulator — Build 05

This rebuild removes the generated ellipsoid completely. The viewer loads a real, source-derived anatomical brain atlas containing separate cortical, cerebellar, brainstem, and internal structure meshes.

## Launch

**Windows:** double-click `Launch-CyberBrain.cmd`.

You can also open `index.html` directly. A small local web server is more reliable because browsers apply different security rules to files opened with `file://`.

## Controls

- Drag: rotate
- Wheel: zoom
- Right-drag: pan
- Click the real anatomy or use the left region list: activate a region
- `W`: wireframe
- `X`: expose internal anatomy
- `R`: reset view
- Space: auto-spin
- Escape: clear selection

The app requires an internet connection for Three.js and the 4.4 MB anatomical GLB model. It tries jsDelivr first and GitHub Raw second.

## What changed

- Real anatomical mesh replaces every procedural sphere, lobe primitive, fake cerebellum, and cylindrical stem.
- Functional selections are mapped to named anatomical structures inside the model.
- Selected anatomy changes to green; it is not covered by floating spheres.
- Internal selections automatically fade the cortex so the hippocampus, amygdala, and thalamic structures can be seen.
- The WebGL stage is physically constrained between the left rail and the right HUD.
- Bloom was removed to protect cortical folds and surface detail.

## Anatomy asset attribution

The model is loaded from the open-source [Brain Project](https://github.com/itayinbarr/brainproject), built from Z-Anatomy / BodyParts3D and related open atlas data.

- 3D anatomy assets: **CC BY-SA 4.0**
- Attribution: © Z-Anatomy contributors and BodyParts3D / DBCLS
- Educational visualization only; not for clinical use

See `NOTICE-ASSET-LICENSE.md` for the complete notice used by this build.
