# Jigu Hybrid V8.1 — experimental development benchmark

## What changed
- Actual existing V6.3 binary temple-segmentation checkpoint (ResNet18 U-Net, weak-teacher supervision), safely loaded with `weights_only=True`, CPU inference on each usable image; no full component YOLO or SAM inference. AI masks support side-track fallback and temple colour estimation; transparent front aperture and filled/opaque lens detection remain pixel-based.
- Opaque/tinted lenses: automatically separate two filled lobes by morphological opening, estimate inner contour using radial edge transitions and dark-frame contrast, record estimated lens tint and fixed assumed alpha 0.65. Convex silhouettes approximate edges, not optical transmittance.
- Side selection prefers two separated bands and excludes detected lens-pair views. Fallback uses foreground-supported V6.3 mask columns; it permits one visible track and mirrors a shared profile. No anatomical left/right verification, no calibrated depth.
- Shape ranking plus normalized rim-wall thickness penalty; all 11 candidates may be tried with existing warp and mesh gates. This is a structural cue, not a verified material classifier. Source materials sampled independently for temples and lenses; no recovered texture maps or physical material properties.
- Endpiece extension: contiguous outboard foreground rays permit local longer radial widths. Retain the trial only when it improves the fitting-image proxy by >=0.002 (or original mesh creation fails) and satisfies the same topology/contact gates. Complete bridge/endpiece/hinge/nosepad recovery is not achieved.
- Existing `tracking_v792.zip` is byte-identical to the previous V7.9.2.1 hotfix. The GLB contract is validated with its original `fit.mjs`. No changes to the tracking algorithms, geometry conventions, or backend. New models require actual webcam fitting tests.

## Benchmark provenance and limitations
`verified.csv`: 108 exact archived image bytes, 27 V8 development products. `additional.csv`: 32 exact archived images, eight products selected in sorted product-group order (four optical, four sunglasses), excluded from V8 groups, V7 geometry pilot, and V6.3 checkpoint training/validation manifest. These images are from the older dataset's train split; not newly acquired independent ground truth. Early passes inspected and used to refine algorithm, so the entire benchmark is development, not a blind holdout. View labels are used by the evaluator after reconstruction, never supplied to the fitting function. Wrong-view exports are diagnostic only, not successful correct-view reconstructions. No commercial image/weight/template rights verification.

## Run (Google Colab CPU or compatible local Python)
Install `requirements.txt` and a compatible PyTorch/torchvision pair. Colab typically already includes PyTorch. Checkpoint stored in `model63/best.pt`; do not load untrusted pickle files. Use a new empty output folder or delete previous `v81_report` and `ai_masks` to avoid resuming stale reports.

```
python code/benchmark81.py .
python code/audit81.py .
python -m pytest -q code/test_v81.py code/test_v8.py -k 'not batch_rejections and not refined_output_gate and not all_exported_models_reopen and not refinement_improved_proxy'
```

Full benchmark uses 3 CPU workers. Optional `--pilot-only` processes the 3 original rejections and 8 additional products. Run the full benchmark in a clean directory for final results. The audit independently reopens each GLB, checks topology, SHA256, anchors and projects actual geometry; the geometry screen during fitting is a limited surface triangle screen, not complete collision/penetration testing. Front proxy and lens IoU are fitting-data metrics, not independent accuracy.

For VTO contract verification:
```
python -m zipfile -e tracking_v792.zip tracking_v792
node code/check_vto81.mjs . tracking_v792
```

For browser test using a particular model (the output folder must not exist):
```
python code/make_vto_demo.py tracking_v792.zip v81_report/164_luspl00883/diagnostic.glb v81_report/164_luspl00883/diagnostic.fit.json new_demo
```
Only GLB assets, fit metadata and startup port are changed, original code untouched. This remains a diagnostic, no measured metric scale, no independent temple reconstruction, no certified optical properties, no complete hardware geometry, no physical fit certification or merchant approval. Official Khronos validation is optional and must be run separately if validator is installed.
