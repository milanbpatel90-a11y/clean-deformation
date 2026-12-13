# Temple inspection and repair · 12 December 2026

**Nine isolated pairs passed. All assembled products remain on hold.** The evidence applies to the exact review GLBs identified by SHA-256 in [results.json](results.json). These copies do not replace the original meshes or change the production registry. Grey arms show the repaired geometry for inspection. Material, texture and branding fidelity were outside this check.

## Results and next decisions

| Model | Target mm | Arm preparation | Assembly evidence and next action |
|---|---:|---|---|
| Browline Orange | 141.843 | Preserved calibrated native shafts | Both arms contact their named hinges. Existing separate 14-case geometry approval remains scoped to that bundle. Verify motion, actual product measurements and live fit. |
| GT_001 | 155.019 | Adjusted the middle of each shaft and normalized opposite side labels with matching pivots | Arm surfaces intersect the frame and temple joints. Resolve the hardware interfaces against the actual assembly before promotion. |
| Rectangle Plastic | 145 | Separated the two shafts from one mesh, corrected inward winding, fitted length | Review copy excludes the large cube and remaps the combined front and lenses. Check insert and fastener contacts. Keep the original disabled. |
| Cat Eye Gold | 143.9 | Reconstructed | Each named hinge is just two triangles, about 8.94 mm from its arm. Replace these surfaces with measured hardware. |
| Geometric Metal | 135 | Reconstructed | No dedicated hinge. Obtain hinge geometry and correct the dimensions of the front. Four tangent-space warnings remain in the assembly. |
| Oversized Clear | 126.3 | Reconstructed | The parts previously labelled hinges sit at the nose. Define lateral hardware on both sides. |
| Round Wire Metal | 143 | Reconstructed and corrected depth direction | No separate hinge. Confirm the large change from a roughly 117 mm estimated shaft to the 143 mm metadata target. |
| Rectangle Metal | 152.4 | Reconstructed | Approximately 0.064 mm to each hinge. Establish attachment points and test rotation. |
| Slim Rectangle Steel | 150.5 | Reconstructed | Approximately 0.064 mm to each hinge. Verify pivots and fix the front bridge width. |

## Scope of the pass

Each side must reload as a single closed, outward-facing solid in the correct half-space with finite, nondegenerate geometry. The pair must have no detected self-intersections or mutual intersections, zero Khronos errors and warnings, a 128-section bilateral discrepancy of at most 0.5 mm and arc lengths within 1 mm of the target at both 128 and 256 sections. Geometry fitting uses 96 sections. The largest 128/256 residual was 0.239 mm rounded up. A denser independent 1,024-section check on Rectangle Plastic found approximately 0.46 mm. These are CAD sampling results, not accuracy measurements against physical products.

Only Browline Orange and GT_001 use hardware-center references. Seven models use estimated shaft ends. Six incomplete assemblies use approximated elliptical cross sections from source envelopes. The fitting step preserves the first 8 mm and translates the rear region rigidly relative to each prepared shaft. The six reconstructed pairs also have a recorded rigid placement offset. Closest-surface checks found positive clearances of 0.025–0.064 mm and no front-surface intersections on those six. A close rim is not a mechanical attachment. The remaining three assemblies have hardware contact or overlaps requiring interpretation. No motion, manufacturing or wearer-fit certification is implied.

54 raw source files were screened for the expected paired mesh names. None has a verified pair mapping and registered target dimensions. No anonymous mesh was rescaled or promoted. The older loose Browline is superseded by the calibrated version for this review.

## Reproduction

Use a Linux Python 3.12 environment with Open3D runtime libraries and Node.js. From the repository root run the following commands.

```sh
python -m pip install -r requirements-review.txt
npm ci --ignore-scripts
python -m scripts.repair_temples
python -m pytest -q tests/test_temple_repair.py
```

The script writes review assets to `output/internal-review/temples` and updates the inspection report. All assembly previews are private review copies. Production still requires reliable joint bindings, full-frame validation, commercial rights evidence, measured reference products and live try-on approval.
