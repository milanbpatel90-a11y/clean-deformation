# Phase 3 changes

- Added conditional continuous Browline deformation for the split front, hinge wrap, posterior bend, measured brow wall and physical shaft length. Added fixed bridge attachment bindings, bilateral radial contour transfer and final contour-distance checks.
- Added a local internal-review generator with isolated output paths, review metadata, serialized geometry validation and Khronos validation before publishing the review file. Merchant eligibility remains tied to the production registry.
- Added physical calibration inputs, near-frontal bilateral aperture checks, resolution-independent scale fusion, per-dimension provenance, authenticated measurement preview and dashboard corrections.
- Added a topology-preserving post-basis shaft correction for Gold internal review. Kept the unsuccessful Blender groove trial outside the template registry.
- Added tests for calibration, resolution changes, conflicting anchors, pose ambiguity, view fusion, review generation, authentic Gold ordering and synthetic tracking. The evidence directory contains sample GLBs, Blender images, pilot outcomes and two viewport screenshots.

### Reproduction

From the repository root, use the Python virtual environment and the existing Node tools under output/gltf-validation. Run the following module entry points.

| Check | Command |
|---|---|
| Geometry sweep | `python -m scripts.phase3_sweep --count 1100 --workers 4` |
| Optical contour trials | `python -m scripts.phase3_contours` |
| Gold native and combined | `python -m scripts.phase3_gold` |
| Product pilot | `python -m scripts.phase3_pilot` |
| Synthetic pose and browser | `node scripts/phase3_tracking.cjs` and `node scripts/render_previews.cjs --phase3 --viewer-only` |
| Blender previews and trial cut | `blender -b --factory-startup --python-exit-code 1 -P scripts/blender/phase3_review.py` |
| Tests | `python -m pytest tests -s -q --tb=line` |

The product pilot requires the two supplied local Desktop folders. The format and browser checks require Node, the glTF validator and the browser dependencies used in Phase 2. The former source assets and prior reports remain available.
