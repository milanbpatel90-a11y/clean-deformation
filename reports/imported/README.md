# Imported eyewear geometry for internal review

Nine GLBs were downloaded. [Source records](../../backend/geometry_fitting/import_sources.json) contain the URLs, hashes, Khronos checks and selection decisions. Six files remain reference-only because their geometry is combined, duplicated or contains an occluder. None of the original models was accepted as a drop-in deformable mesh.

| Source | Rebuilt geometry | Permitted use in this branch |
|---|---|---|
| [WebAR glasses1](https://github.com/WebAR-rocks/WebAR.rocks.face/tree/819cdbad4e87a43635d5f9724e30f277a7e7964d/demos/VTOGlasses/assets/models3D) | Thick full rim, nine parts | Opt-in contour comparison and preview |
| WebAR glasses2 | Aviator with pads and upper bridge | Three engineering examples only |
| [Khronos Sunglasses](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SunglassesKhronos) | Aviator with pads and upper bridge | Three engineering examples only |

The importer projects the source lens triangles into separate masks, then rebuilds the optical loops and all hardware with JIGU. It does not preserve the original mesh topology, texture, logos or exact curvature. The two aviators map 11 components and include an extra upper bridge. The thick profile explicitly omits separate pads. The JSON sidecars describe dimensions, bindings, landmarks and measurements. Each nominal case has two additional variants with lens width changed by ±1 mm and height by ±0.5 mm. Width 136 mm, arm length 140 mm, material, colors, pad sizes and hinge heights are assumptions. No physical fit claim is made.

## Results

- All nine rebuilt files passed serialized mesh, seating, temple, attachment, collision and Khronos checks. The extra bridge has its own mount distance checks. [Geometry results](geometry.json) record the output hashes. Maximum measured hinge drift was 0.401 mm rounded up, temple length error under 0.002 mm and lens depth gap 0.04 mm.
- The trained 11-class model ran on 152 hash-checked test photos. [Product results](products.json) cover 38 products using the cached detections and masks. Seven matched glasses1 and all seven already passed the original beta. The additional filter checks lens aspect ratio within 12% and normalized contour RMS at most 0.04 on both sides. These are provisional engineering thresholds. Actual product contours drive the preview. A separate four-photo CLI run on 192/pl5244 reproduced the same output hash.
- Chromium and Three.js loaded the nine examples and seven product outputs at three synthetic yaw angles each. Live webcam stability, occlusion, physical fit and photographic similarity remain unverified.
- 42 focused tests passed with one pytest deprecation warning. No training, production changes or commercial clearance. The original beta stays available unchanged. Automatic double-bridge recognition is still missing. None of the previously rejected sunglasses has been recovered.

## Reproduce from the branch

Install the existing review dependencies and run npm ci. Use the extracted package's sources directory or specify a new directory for automatic downloads. Keep the source files outside Git. Run these commands from the repository root.

```sh
python -m scripts.import_eyewear ../sources
python -m scripts.import_photo_trial ../sources front.jpg angled.jpg side.jpg folded.jpg
python -m pytest -q tests/test_beta.py tests/test_imported.py tests/test_phase4_reconstruction.py tests/test_template_loading.py tests/test_template_certification.py
JIGU_BROWSER_SET=imported python scripts/beta_browser.py
JIGU_BROWSER_SET=imported-products python scripts/beta_browser.py
```

The last two checks use Python Playwright and Chromium. Files are written under output/internal-review. Only the isolated CLI uses the imported matching filter. The existing production matcher and browser approval flags are unchanged.
