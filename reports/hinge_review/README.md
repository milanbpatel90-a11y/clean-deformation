# Jigu • Engineering review, 13 December 2026

**Commercial release remains on hold.** This branch adds the review workflow without approving any production templates. The geometry certificate covers only 14 Browline Orange settings. It does not certify photo measurement accuracy, mobile fit or commercial rights.

Download [Jigu-Hinges.html](Jigu-Hinges.html) as a raw file and open it locally in a WebGL2 browser. It contains the 12 procedural review frames and Three.js. No external catalog photographs or private weights are embedded. The [geometry report](results.json) records both attachment points, pivot spacing and file hashes for each frame. The 0.01 mm clearance is a design setting. The three changed front widths still require physical confirmation. [Rendering checks](render.json) used a simulated mobile viewport.

## Segmentation and photos

[Benchmark arrays](benchmark.json) give the photo count, left hinge IoU, right hinge IoU and mean IoU over nine foreground classes. The V4 weights stayed frozen. Thresholds selected on 148 validation photos improved left and right hinge IoU on 152 test photos from 59.64% and 54.00% to 61.66% and 56.48%. Sunglasses remain weak at 24.41% and 15.74%. References were AI drafts.

[Automatic views](trial.json) and [recorded views](roles.json) use the same order of 38 products. Source identifiers have been omitted. All 38 folded images were classified as front automatically. Explicit roles corrected routing. Without independent physical measurements the width defaulted to 135 mm and every trial stopped before GLB export. No photo-based physical validation is claimed. Next collect measured pairs, obtain asset rights evidence and verify live mobile tracking.

## Reproduction

Use the dependencies in the geometry workflow and CPU PyTorch 2.8.0. Run from the repository root.

    python -m scripts.replacement_frames
    python -m pytest -q tests/test_hinge_review.py tests/test_fusion.py tests/test_replacement_frames.py tests/test_template_certification.py
    python -m scripts.photo_review MODEL MANIFEST NEW_OUTPUT_DIRECTORY recorded

The focused run on 4f9fd97 passed 29 tests. The manifest CSV columns are product, front, angled, side, folded and optional extra (top). Use paths relative to the CSV. The review model digest is checked by backend/segmentation/hinge_review.py. Keep weights, image inputs and identifiable review records private. See [research sources](../../experiments/jigu/anatomy/README.md).
