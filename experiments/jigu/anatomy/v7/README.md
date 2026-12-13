# Jigu V7 · Nose-pad correction and sunglasses experiment

Start with queue_v7.csv and labels/ for the updated 750 non-front crops. Use the original V5 annotations for front views. All outputs remain AI drafts. No model is authorized here to drive 3D fitting.

## Correction pass

The original queue and immutable crop inputs are in the adjacent v6 folder. Original status and pixel counts are historical. The appended fields include the new decision, review state, area and file digest. corrections.csv lists all 102 selected cases. Before, source and fixed folders contain the matching images. 75 disagreements kept correct empty labels after false detections. 18 had individual contours redrawn. Of nine holds, five received contours, three had continuous molded supports, and real_000096 has occluded pad regions marked ignore. The historical rejection real_000563 remains quarantined for its ambiguous profile. It was omitted from pixel training. Product-level presence uses its companion views. All 648 remaining labels are unchanged. AI review can still miss translucent parts and hardware.

PNG maps are 200 × 160 crop labels. 0 means no exposed pad, 1 unresolved side, 10 wearer left, 11 wearer right, 255 ignore. ID 1 conflicts with the anatomical lens class and must never be pasted into the full semantic map. A single angled annotation targets the exposed far pad. Profile contours can include parts of the hardware. See fix.py for all vertices. Yellow means ignore in the review.

## Sunglasses experiment

Two CPU Extra Trees models estimate product presence and local segmentation. The product score uses three source views. The pixel model uses image position, gradients, color and context. Training uses only training products, with 44 additional training-only geometric guides in trainmarks.txt (160 × 128 coordinates and ellipse axes). Those guides affect training and do not replace the 750 master labels. View cutoffs were chosen by validation IoU. The presence threshold was set at 0.35. Validation sunglasses lacked positive products, so calibration for sunglasses is limited.

Tests reuse 7 sunglasses products with only two positives. All 21 photo IDs remain out of training, though earlier failure analysis and corrections saw test images. This is a development comparison, not an unseen external benchmark. Original V6 masks were frozen for scoring. A separate Astra pass used source photos without labels or predictions for reference/. Check notes.csv for two uncertainties. No human verification. Pooled IoU counts intersections and unions across all images and ignores reference 255. Presence is any positive pixel, even if location is wrong. The product gate also suppresses V5 front proposals for low scores. This removed two false alarms without changing true-positive outlines. Front metrics count wearer sides separately. The new system requires matching views, while the original models could work on individual photos.

- metrics.json contains the two non-front comparisons. baseline/ and candidate/ hold the 21 test predictions. real_000994 is missed. real_000995 includes rim pixels.
- sunglasses/ contains 200 predictions including training examples. Front PNGs are full size. Other views are crops. For production, require fresh independent labels across more products, especially lightly tinted lenses and overlapping arms.
- sun_products.csv lists product scores and pixel areas. front_metrics.json gives the separate gated front comparison using the V5 AI references.

## Reproduce

From v7 install requirements.txt with Python 3.12. Load only trusted joblib files. Run python predict.py angled.jpg side.jpg folded.jpg new_output_dir on centered 2:1 catalog photos from the same product in that order. It returns three crop masks. For front filtering use apply.front on a V5 pad-only proposal with the same product score and settings threshold. Existing V5 checkpoint and outputs remain unchanged.

In a working copy run python fix.py, python sun.py, python benchmark.py --eval and python review.py. The optional python apply.py regenerates all 200 predictions and requires the separate existing v5 folder with proposals and blindpads in the parent directory. The ZIP already includes those generated predictions. No GPU or deployment is needed for inference.
