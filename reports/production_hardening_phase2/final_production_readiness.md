# Phase 2 release decision

| Status | Result |
|---|---|
| Development-ready | Yes. Local generation, CAD inspection, release checks and browser review are operational. |
| Technically validated | Browline Orange for the 14 exact configurations listed in its descriptor and browline_certification.json. GT_001 remains uncertified. |
| Commercially licensed | Zero verified template licenses. |
| Merchant-production-ready | Zero. The real-product pilot generated no merchant GLBs and live face tracking remains unverified. |

### Browline Orange

Blender repaired 115 crossing face pairs across both rims and pads. A second, bilateral groove operation used 0.025 mm left and 0.050 mm right cutter clearance. Intermediate trials introduced new crossing triangles. Only the separately reloaded and checked seated model became the active draft geometry. The prior draft binary remains byte-for-byte available as the Phase 1 candidate. Original source models were preserved.

| Measurement across 14 serialized and reloaded cases | Worst result |
|---|---:|
| Frame width absolute error | 0.042 mm |
| Lens width or height absolute error, either side | 0.010 mm |
| Bridge width absolute error | 0.0011 mm |
| Hinge-to-tip centerline absolute error | 0.058 mm |
| Fixed hinge attachment point separation | 0.186 mm |
| Lens-to-rim depth clearance at 256 independently located samples per side | 0.038 mm |
| Sampled solid penetration / visible aperture gap | 0 / 0 mm |
| Confirmed unintended self-intersections, duplicate rendered faces or nonfinite vertices | 0 |
| Khronos errors / warnings | 0 / 0 |

The native hinge-to-tip CAD centerline is 141.843 mm. The section through the bend follows the shaft centroids, starting at the hardware center through a station 4 mm behind the pivot. The old 137.3 mm nominal value and the 136.94 mm bounding depth measure different quantities. A physical sample was unavailable. Both hinges are represented by finite +Y-oriented hardware with seven transverse vertex levels. Fixed barycentric landmarks tie each hardware piece to its rim and arm. Only these verified hardware contacts are allowed by the exporter. The lens groove permits radial capture while keeping both solids separated in depth. Open3D candidate collisions undergo an exact rational separating-axis test on the exported coordinates.

The 14 requests cover native identity, independent front parameters, angle, four requested temple lengths, combined edits and endpoints of the pre-existing bridge and temple engineering ranges. The descriptor rejects unpublished combinations and custom contours. Values between verified configurations carry no interpolation claim.

### Authentic GT_001

The recovered rest vertices and ordered faces match the 185,686 × 3 × 5 basis. Its coupled frame solver passed its existing dimension checks on native and combined inputs and rejected the incompatible maximum combination. Direct sectioning of the aggregate frame around each lens found up to 2.336 mm of native solid overlap and 2.342 mm after combined deformation. Independent hinge-to-tip arcs exceeded the native target by 1.973 mm and the combined target by 1.103 mm. Both exceed the 1 mm gate. Four native Open3D candidate self-collisions were separated by the exact triangle test. The basis remains the appropriate review path for this topology. Browline's split-frame solver has the verified production geometry configurations.

### Real photographs and browser

Seven of ten reference groups reached the template eligibility gate. Three failed front-image detection. One merchant card supplied a 135 mm frame width and independent lens, bridge and temple dimensions. After calibrating with that width, the pipeline estimated lenses of 59.4 × 54.6 mm for a product listed at 50 × 45 mm. The bridge estimate was 16.2 versus 18 mm and the temple estimate was 130.9 versus 140 mm. Those errors describe image measurement. The CAD error table uses known requested dimensions.

Chrome rendered the model at desktop and mobile viewport sizes. No authorized face footage or live camera test established alignment, occlusion or motion stability. Commercial rights and merchant approval remain withheld.
