# JIGU unified internal preview

One request now accepts four or five photos in any order. Include a straight front, angled and side views on a light studio background. Use distinct photographs of one product. The pipeline uses the existing 11-class checkpoint once per image. No source-model download or manual template choice is needed at runtime.

## Run locally

With the existing review dependencies and npm ci installed, enable JIGU_LOCAL_VIEWER=1 in a development server bound to loopback. Open the viewer using localhost, sign in as owner, select Multi-View photos, then choose **Preview from 4–5 photos**. This displays a temporary GLB. The standard generation button still requires confirmed dimensions and commercial approval.

The endpoint POST /api/review/unified.glb accepts multipart images fields and the existing owner session and CSRF header. The older /api/review/beta.glb route is an alias. X-Jigu-Workflow and X-Jigu-Template identify the selected path. A rejected fit returns 422. The CLI saves a GLB and report under output/internal-review/unified.

```sh
python -m scripts.unified_preview front.jpg side.jpg angle.jpg folded.jpg
```

## Selection and limits

1. Select a bilateral front by lens geometry, confidence and visible temples. Compare median brightness inside each lens with the light border. The provisional tint cutoff is 75% on both sides. Conflicting results require a retake. Mirrored lenses, gradients, shadows or dark backdrops can confuse this heuristic.
2. Route tinted lenses to the existing studio sunglasses fitter. Use the measured photographic contours and require agreement with an eligible sunglass profile.
3. Fit clear frames once. For eligible full rims, compare both contours with the imported reference. If there is no match, retain the independently qualified beta geometry. Padded products use the beta pad checks. No failed geometry export is retried through another workflow.
4. Require the existing serialized mesh and Khronos checks. Production approval and webcam eligibility remain disabled. The assumed frame width and arm length are 136 and 140 mm. Hardware, colors and materials are estimates.

The bundled 64-point profiles are normalized optical outlines derived from the hash-checked GLBs in the imported and sunglasses packs. Rebuild with backend.geometry_fitting.profiles.compile_profiles using the two source directories as pathlib paths. The original CLI tools remain available for isolated trials.

## Verification

[Trial results](trials.json) cover 152 hash-verified photographs across 38 test products. The evaluator replayed freshly computed masks and detections in reverse photo order. The prior flag marks successful products from the separate beta and sunglasses trials. Imported matches overlap the original beta products.

| Workflow | Outputs |
| --- | ---: |
| Imported full rim | 7 |
| Standard beta including pads | 6 |
| Sunglasses | 2 |
| Rejected | 23 |

All 15 previous successes were retained, with no additional passes. This is 39.5% coverage and says nothing about physical or visual accuracy. Chromium loaded all outputs at three simulated poses. Live tracking was not tested. A separate viewer test used a fixture response to check multipart submission and GLB display. FastAPI TestClient ran real inference with owner identity overridden for one product per workflow and one rejection. Anonymous and editor requests were denied.

To repeat on an extracted V2 dataset, start with a clean unified output directory. Browser checks require Playwright and Chromium.

```sh
python -m scripts.beta_trial /path/to/Jigu-V2 --unified
JIGU_BROWSER_SET=unified python -m scripts.beta_browser
python -m pytest -q
```
