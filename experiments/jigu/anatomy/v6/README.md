# Jigu nose pads · Multi-view experiment 06

Review only. This model must stay disconnected from automatic fitting. V5 front weights are unchanged. Use the separate Jigu-1000-Review.html for interactive inspection.

## Data

All 750 non-front source JPEGs were checked against index.csv. The package includes the 200 × 160 bridge crops, weak labels, predictions and 750-row queue. The original photos remain in the V2 dataset. Views 1, 2 and 3 denote angled, side and folded. Only this camera setup and orientation are supported.

Source contact sheets were inspected by product. points.txt uses the front photo number as product key. Coordinates are in a 100 × 80 window of a 400 × 200 catalog photo, starting at y=60 and x=60,12,150 respectively. The columns after the key give angled center x,y,radius, side center x,y,half-width,half-height and folded screen-left center x,y,radius. Ellipses, intensity filters and reflection for folded pairs approximate material. A zero guide can indicate an uncertain product or occlusion. Products considered molded from the front and contact sheets get provisional empty masks. An empty mask is not a verified negative. Angled labels target the exposed far pad only. Side guides may include hardware or occluders and can miss the second pad. Unknown pixels display as transparent. Full holds are excluded from model fitting and scoring.

These PNGs are pad-only. 0 means no draft, 1 means visible material with unresolved side, 10 and 11 mean tentative wearer left and right, 255 means ignored. Never merge ID 1 into V5 anatomical masks because it would become lens. Predictions use the same scheme without ignored pixels. The queue includes the original flags and source status. HOLD needs a new judgment. DISAGREE means different presence decisions. REVIEW still requires checking.

## Evidence

OpenCV random forest with 64 trees, image position, view and local appearance, trained on CPU using 519 crops. A validation split of 111 crops selected per-view thresholds. A separate 111 test crops across 37 products were scored for binary visible-pad overlap, ignoring 255. See groups.json for category totals and metrics.json for all partitions. Presence counts use any nonignored predicted pixels. Draft reference creation uses the same geometry convention across splits. These results measure agreement with weak labels. V5 scores used a different target and cannot be compared directly. Angled sunglasses had zero overlap. Side and folded sunglasses also failed. Review those products before further training.

## Run from this folder

Install numpy and opencv-python-headless==4.12.0.88. Optional highres.py needs torch. The standalone model is pads.xml.gz.

- python infer.py photo.jpg angled output.png produces an original-size review PNG. Supply angled, side or folded for the confirmed orientation. Pixels outside the crop are unset.
- python check.py checks dimensions, product separation and test totals.
- python train.py refits the CPU model on bundled crops. Use a working copy because outputs are replaced.
- python highres.py ../images expects the original V2 images directory and CUDA. This experimental 400 × 320 U-Net uses the same weak crop targets. Only a CPU smoke test with --smoke ran. No higher-resolution checkpoint has been trained. Correct boundaries first.
- core.py regenerates crops with ../images present. build.py needs the previous ../v5 folder to rebuild the separate review page. Neither is needed to open the delivered HTML.

## Review

Open the HTML locally in a desktop browser. It starts with test photos in blind mode. Choose a view and category. Record an outline, explicitly record no visible pad, or mark uncertain. Export JSON before closing. The page has no persistent autosave. Viewing an AI overlay before recording marks that image assisted within this session. Use a separate independent reviewer who has never seen the labels for a formal benchmark. The tool cannot verify reviewer identity or earlier exposure. Orange means unresolved side. Keep the raw exports.

Run python benchmark.py jigu-review.json for binary agreement on unassisted test records for views 1–3. It skips assisted and uncertain records. Front records are exported but are outside this script. No human scores are included. For production use, review the full source images and obtain a second independent assessment of ambiguous cases.
