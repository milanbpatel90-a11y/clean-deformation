# Production readiness

**Release decision: hold merchant generation and VTO approval.** The active registry has zero approved templates. Draft geometry and screenshots in this report are offline review assets.

## Template disposition

| Template | Frame overlaps before → after | Self-intersecting triangle pairs | Contacting part pairs | Lifecycle |
|---|---:|---:|---:|---|
| browline_orange | 1337 → 0 | 115 | 6 | draft |
| cat_eye_gold | 1104 → 0 | 0 | 13 | draft |
| geometric_metal | 0 → 0 | 4228 | 11 | draft |
| oversized_clear | 852 → 0 | 71 | 11 | draft |
| rectangle_metal | 15016 → 0 | 3548 | 14 | draft |
| rectangle_plastic | 0 → 0 | 0 | 5 | disabled |
| round_wire_metal | 827 → 0 | 62 | 11 | draft |
| slim_rectangle_steel | 42136 → 0 | 3438 | 16 | draft |

The overlap column counts coincident Frame triangles in world coordinates. Open3D measured self-intersections on welded diagnostic copies. Pairwise contacts include hinges, fittings and lens seats. The geometry lacks reviewed interface definitions that distinguish intentional contact from defects. The legacy verifier could not establish safe deformation for Rectangle Metal and stopped its altered sample. Other altered samples have individual stage results in deformation_accuracy_report.json.

## Measurements and serialization

The Browline source front measured 140.35846 mm across its rims. The left lens measured 50.70953 × 36.80025 mm, the bridge 15.63100 mm and the left temple depth span 136.94084 mm. The GLB authoring copy stores the native front at 0.14035846 m. Native landmark candidates use the named bridge and hinge geometry. Physical pivot and contact calibration still require review. The combined 144 mm request hit 144.000 mm across the deformed front. Native identity displacement was 0 mm. Reported left-lens/front dimensional accuracy does not establish temple arc length, optical seating or appearance.

GT_001's actual LFS delivery passed rest-position, face-order and basis compatibility checks. Its separate review engine produced a 142 mm frame, 56 × 37 mm lens, 18 mm bridge and 155 mm landmark-to-landmark temple length on the combined request. The independent parameter suite and feasible grid are recorded in the tests. The coupled all-maximum request and deliberately invalid width were rejected. Temple length in this engine is a landmark chord. The calibrated model does not supply a validated temple bend parameter or a measured centerline arc.

Khronos Validator examined 21 binaries. It reported 0 errors and 4 warnings. The warnings are on the original geometric_metal asset. The validator checks file conformance. Geometry contact findings remain release blockers.

The hardening checkout passed 98 tests and four subtests, with one historical skip. The complete run exited 0.

## Browser, data and performance

Chrome 158.0.8127.37 loaded the actual viewer with an authenticated-profile fixture at 1280 × 800 and 390 × 844. The offline Three.js renders include front, side, top, three-quarter and hinge views. No physical mobile device, live camera, real merchant account, Wasabi upload, Railway deployment or Vercel deployment was exercised.

The offline CPU sweep took 25.86 s with a process peak working set of 445.6 MiB. This run includes source loading, deformation, review-copy export and reloading. It excludes image segmentation, network and browser time. See performance_report.md for the cumulative profile.

Fifty-four raw GLBs comprised 50 unique SHA-256 hashes. None was approved. The real-product batch contains zero verified product IDs. To measure commercial similarity and photographic accuracy, supply a product manifest linking real front and side images with merchant measurements and their acquisition method.

The tracked six-class YOLO model returned zero detections on three generated sample photos. The image pipeline rejected all three before selection and wrote no output files. A separate repository checkpoint detected two objects on the Browline sample but supplies a single eyewear class. Component-level and real-world accuracy remain unverified. The detailed smoke results and weight hashes are in reference_image_smoke.json and segmentation_weights.json.

## Conditions for release

1. Establish commercial-use rights for each candidate and document the source license.
2. Review the intersection pairs and repair unintended surfaces in the source geometry. Author seating loops, paired hinge bindings and cross-sectional temple centerlines with physical reference measurements. Confirm winding, UVs, color and lens material against product photography.
3. Use those bindings to certify intended contacts independently, then exercise every supported range and contour family on the exported mesh. The current final check conservatively rejects contacting surfaces. Later certification needs documented intended interfaces, especially for full-rim seats.
4. Validate with real images, physical measurements, camera tracking and the staging merchant publication path before setting the bundle and registry lifecycle states to production.

## Reproduction

From the hardening checkout, the Blender command executed was:

```powershell
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' -b --factory-startup --python-exit-code 1 -P scripts/blender/batch_process.py
```

Offline verification commands included `python -m scripts.audit_raw_templates`, `python -m scripts.inspect_contacts`, `python -m scripts.verify_deformation`, and `node scripts/render_previews.cjs`. The Chrome script uses three@0.162.0, playwright-core and gltf-validator installed under output/gltf-validation. Python offline diagnostics use Open3D and psutil. See test_results.md for the executed test scopes and process exit status.
