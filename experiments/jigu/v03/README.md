# Jigu Hybrid V3 — anatomical component, contour & landmark solver

## Run in Colab
Upload Jigu_Hybrid_Annotation_V3.ipynb and run the cells in order. The notebook reads the saved V2 pilot, manifest and original photographs from Google Drive. CPU is enough; no model downloads or training. It creates a new timestamped V3 output directory. Original masks and metadata are untouched.

## What is implemented
- Preserve all V2 visible candidate masks losslessly and never resurrect rejected V2 components.
- Extract closed frame apertures agreeing with existing lens masks; conservatively propose local gap closure or bounded interior hole fill separately from visible masks. The proposal is not an occlusion classification or ground truth.
- Rim topology check using enclosed aperture overlap and boundary support, retaining holes in PNG, contour hierarchy and RLE.
- Evidence-gated wearer-relative front/rear and mirrored mapping; explicit per-temple identities with duplicate assignment rejection. No automatic pose or reliable laterality model yet. Optional metadata template is NOT pre-approved. Only fill confirmed evidence.
- Temple centerline retention and frame-supported endpoint candidates; hinge/tip candidates are not physical pivots. Lens aperture extrema and projected measurements. Optional coplanar rectified scale only for observed closed front/rear apertures. No 3D physical measurements without calibration.
- Group observations using manifest product IDs; groups may contain variants, so no numerical multi-view fusion is performed.
- Neutral draft COCO-style uncompressed RLE export, and per-mask raster-checked draft polygon candidates. Neither is production training truth. Never train directly on this output; no YOLO .txt labels emitted.

## Reproduce the offline run
From this directory, install numpy pandas scipy scikit-image Pillow opencv-python-headless pytest in a Python environment, then:

```python
import hybrid_v3 as v
v.run('v2_input', 'new_output')
```

Run `python -m pytest -q test_v3.py` to validate the included regression outputs. The supplied V2 archive contains masks and overlays, not original full-resolution photos. The actual run uses mask-only overlay backgrounds. The Colab run uses original photographs and saves preview thumbnails for review. No repository modifications made.

## Remaining blockers
Five observed closed lens apertures plus one local gap closure hypothesis; three closed-rim checks remain unresolved among eight retained rim candidates. All 46 V2 candidates retained. No anatomical side-specific assignments without metadata. No verified hinge or nose pad masks. No calibrated measurements in offline data. No independent accuracy benchmark or trained YOLO checkpoint. Full front/rear/side classification and genuine multi-view reconstruction remain pending. Only training pilot images are processed; test images are not used to tune thresholds. Commercial image/model rights still need validation.
