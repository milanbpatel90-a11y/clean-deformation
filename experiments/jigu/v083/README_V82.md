# Jigu V8.2 — experimental view-aware hybrid reconstruction

This package preserves the V7.9.2.1 tracking ZIP unchanged. It is NOT a production release or a full trained multiclass network. The V6.3 checkpoint is a binary temple segmentation network; no verified full-component model was found in the available archives. Existing 140 temple masks are reused only after both input and mask SHA-256 checks against the V8.1 local report. 32 new images run actual CPU inference. The front component proposal map is derived from projected fitted geometry and observed foreground, not independent human annotations. It includes unknown foreground (255); left/right names follow model coordinates, not independently established anatomy. Side AI mask is separate binary evidence.

## Run in Colab or locally
Install `requirements.txt` and a compatible torch/torchvision pair. Run from an extracted input ZIP in an empty folder:
```
python code/benchmark82.py .
python code/bridge82.py .
python code/audit82.py .
python -m pytest -q code/test_v82.py
```
Optional Node contract check: extract tracking_v792.zip into tracking_v792/ then `node code/check_vto82.mjs . tracking_v792`.

The first benchmark stage is resumable. Use a new folder for a fresh run. The two previously wrong-view sunglasses receive automatic selection first; if unsuccessful, a catalog-labelled front is supplied as an explicit guided recovery experiment. No labels enter the automatic inference or additional-product scoring. Novel archived dataset groups are selected outside previous V8/V8.1 groups, V7 geometry pilot and V6.3 checkpoint training manifest. They are not newly acquired physical products or a certified independent holdout; the broader archived dataset has been used in earlier work.

For your own studio-background photos, run `python code/reconstruct82_cli.py photo1.jpg photo2.jpg photo3.jpg photo4.jpg --output merchant_trial`; if ambiguous, rerun into a new folder with `--front photo1.jpg` ONLY after merchant confirms the actual front. The CLI runs the first reconstruction stage; the batch stage-two bridge refinement uses the dataset manifest/report layout. It does not support arbitrary backgrounds, calibrated cameras, or independent physical measurements. Rejections must not be published.

## Methods and limits
- Opaque front/rear score uses lens-temple overlap and horizontal dark structure. Low margin triggers abstention. This heuristic is not a trained view classifier.
- Distinct projected side bands can drive different temple profiles and vertical thickness, using a bounded template depth and unverified assignment. The left/right permutation is not solved. Single-track/unsafe cases retain shared geometry. Ear-tip depth and splay are not independently recovered.
- Stage-one bridge trial tests near template height. Stage two isolates observed foreground between projected rims, extrudes a single silhouette with prior depth, and requires improved fitting-image overlap, both rim attachments and no unexpected surface contacts. Double bridges, nose pads and detailed mechanical hardware are not reconstructed; bridge anchor remains estimated. Stage-two accepted trials retain previous GLB and fitting metadata for comparison.
- Embedded PNG textures and UVs use masked front projections for rims/bridge, shared side color strips for temples, and robust row colors for opaque lens gradients. These are appearance estimates; lighting, occlusions, reflections, mirrored/back surfaces, alpha 0.65 for sunglasses and PBR factors are not calibrated. Texture previews are CPU orthographic face-centroid samples, not WebGL screenshots.
- GLB geometry and fitting contracts checked, but triangle screens exclude adjacent crossings, containment and penetration depth; expected attachments require mechanical verification. Official Khronos validation is optional and not claimed unless run. No commercial rights are certified. No repository changes or deployment.
