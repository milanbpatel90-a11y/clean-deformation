# Phase 2 changes

- Replaced the Browline draft copy with a locally repaired, seated GLB. Retained the Phase 1 binary, all original source models, material boundaries and the absence of source UVs. Blender scripts reproduce the local shell unions and clearance trials. The final right-hand clearance uses `--triangulated --clearance=0.05`; the left remains 0.025 mm.
- Added independent rim-aperture projection, signed in-plane distances and paired depth intervals through both solids. Added closest-point surface bindings, screw-centered rotation, and a hinge-to-tip curved length solver with rigid root and ear-bend zones.
- Added exact intersection confirmation, post-serialization bilateral checks, discrete configuration enforcement and digest-bound commercial release evidence. Kept the externally selectable production registry empty.
- Removed generic checkpoint auto-selection, checked the model task and class schema, and aligned inference masks to the original BGR image. Added an annotation preflight and seeded CPU training entry point.
- Ran comparative inference and full generation entry points on the supplied real photos. Preserved product references by path. Pilot photos and weights were not redistributed.
- Changed the browser to require validated metre-space landmarks before camera acquisition and to hide stale poses when tracking is lost. Export metadata defaults to unapproved try-on.
- Added 11 regression cases. The report directory includes before/after Blender images, bilateral hinge close-ups, final and rejected review GLBs, per-pair analysis, product CSV, eligibility audit and browser evidence.

### Reproducing the checks

Run commands from the repository root using the project Python environment. Run `python -m scripts.phase2_geometry`, then `node scripts/certify_browline_cases.cjs`, `python -m scripts.phase2_intersection_visibility` and `python -m scripts.phase2_gold_interfaces`. The Node checks use the same local glTF Validator, Three.js and Playwright installation under output/gltf-validation as Phase 1. Run `node scripts/render_previews.cjs --phase2 --viewer-only` for the Chromium check and format diagnostics. Run `python -m scripts.phase2_product_pilot REFERENCE_ROOT` with the folder containing both supplied product directories. Run `python -m pytest tests -s -q` for regressions.
