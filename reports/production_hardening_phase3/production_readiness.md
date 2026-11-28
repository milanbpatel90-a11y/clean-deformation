# Phase 3 release decision

| Area | Decision | Evidence |
|---|---|---|
| Development readiness | Ready for internal review | The dashboard, calibration, geometry exporter and deterministic checks run locally. |
| Browline technical validation | Continuous requests are eligible for per-export validation | 1,092 generated GLBs passed the geometry and Khronos gates. All eight deliberately invalid requests were rejected. |
| GT_001 technical validation | Withheld | The order-preserving shaft correction passed the native and combined length tests. The optical interface still fails. |
| Product similarity | Unverified | The ten-product pilot yielded no compatible, dimension-confirmed review model for visual comparison. |
| Physical measurement accuracy | Limited evidence | On one independently dimensioned product, errors were +1.96 mm lens width, 0 mm lens height and +1.35 mm bridge. The front-only temple assumption was 9.1 mm short. |
| Live VTO readiness | Unverified | Desktop/mobile viewport loading, approval rejection and synthetic pose arithmetic passed. No authorized live or prerecorded participant session was available. |
| Commercial production | Hold | Zero candidates have documented commercial rights. |

### Browline geometry

The 1,100 trials include one native case, 16 endpoints, 112 pairwise endpoints, 963 seeded random combinations and eight invalid requests. Across accepted exports, worst errors were 0.042 mm frame width, 0.010 mm lens width, 0.001 mm lens height, 0.001 mm bridge width and 0.060 mm hinge-to-tip length. Maximum fixed hinge separation was 0.246 mm and maximum bridge attachment separation was 0.017 mm. The largest sampled lens depth clearance was 0.038 mm. No accepted result had a confirmed unintended intersection or a critical format error.

The verified input envelope and units are in supported_parameter_ranges.json. Every new export must independently pass. The rim thickness control adjusts the measured outer upper-brow wall at the optical midline. It does not characterize every point on a semi-rimless wire. The parameter sweep used native optical contours; the separate contour trial records the accepted and rejected shape changes. The Phase 2 discrete engine mode remains available for compatibility. The production pipeline and local internal-review entry point enable continuous mode.

### Shape and Gold limits

The optical cage uses a shared in-plane radial warp for the lens and rim and blends displacement toward the attachment lugs. This preserves vertex ordering and leaves optical depth available for an independent seat check. Small family-preserving oval, rounded-rectangle and asymmetric changes can pass. The requested exact oval and wider rounded shapes failed collision, topology or envelope checks. ARAP and harmonic cages remain alternatives for larger changes; neither was benchmarked or used to grant approval. [ARAP](https://doi.org/10.2312/SGP/SGP07/109-116) · [Harmonic coordinates](https://graphics.pixar.com/library/HarmonicCoordinatesB/paper.pdf)

On GT_001 the native left shaft changed from 156.992 to 155.071 mm for a 155.019 mm target. The combined left shaft changed from 156.103 to 155.050 mm for a 155 mm target. Both sides retained their original faces and counts. A Blender subtraction trial changed the frame vertex count from 20,718 to 24,083, and right lens penetration remained about 2.34 mm. The derived cut has no validated basis remap and was excluded from selection. The authentic geometry and basis were preserved.

### Product and release gates

Six reference groups needed merchant confirmation, three lacked a usable frontal image, and the one product with confirmed dimensions was incompatible with the supported template. Commercial permission was evaluated separately. The pilot yielded no measured product-similarity score, and did not qualify for expansion to 50 or 100 products.
