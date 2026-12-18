# JIGU 11-component model integration

**Decision — internal review only.** The checkpoint is usable for multi-image segmentation. Physical dimensions, full component-driven deformation and live fit remain unverified. All production export gates remain enabled.

## Model and routing

The base is `b031046` on `feature/jigu-11-component-master-segmentation`, which includes the existing multi-view anatomy integration. The downloaded untracked folder and main branch lacked that interface.

Ultralytics 8.4.240 on CPU loaded `models/jigu_anatomy_11_best.pt` as a segmentation model and performed real inference. The archive root checkpoint and nested best.pt both match the supplied provenance SHA-256 of `da1f959f40ef7e488c5f783379e36876184d497ad6c83daf6b8ad1b700495094`. Training arguments identify YOLOv8s-seg and 1280 pixels. The results CSV has 103 epoch rows. No training was run.

The default GlassesSegmenter, AnatomySegmenter and DeformationPipeline now resolve the trained checkpoint before best.pt. An explicit path or DEFIRM_YOLO_MODEL retains priority. The versioned filename is checked for SHA-256 before loading and for exact ordered names after loading. Multi-view inference uses 1280 and original-resolution masks. The six-class adapter previously discarded paired regions. All 11 now reach the silhouette and component dictionaries. The anatomy layer separately gates instances at 0.60. Raw detections used by the legacy extraction path and benchmark use Ultralytics defaults, so a low-confidence mask may still affect the silhouette. Video frame selection keeps its explicit legacy model.

The six-class baseline remains at `models/best.pt` with SHA-256 `deac564e059649d38bce235539818e96c0c257a9a6e9c59cff821aaa96fb2155`. The historical V3 sources under experiments/jigu/v03 and the standalone anatomy model remain unchanged.

## Semantic agreement

The package reports **68.98% component mIoU and 76.93% mean Dice**. The independent CPU run yielded **68.75% and 76.78%** by averaging the 11 class means. Pooling all 1,273 nonempty image-class pairs instead gives 74.18% and 81.89%. Both fall below the repository's 80% / 85% targets. The small difference from the package scores is unresolved.

All 152 test JPGs matched the source hashes. All 152 original_masks PNGs matched mask_hashes.csv and the master ZIP. The manifest has 699 training, 148 validation and 152 test photos, with zero test-product overlap across splits. This establishes holdout status against the supplied manifest. The exact training dataset tree digest was not independently reconstructed.

The evaluator unions predicted instances per class, excludes reference value 255 and skips pairs empty on both sides. It uses semantic pixels directly so polygon filling cannot close holes in the reference. Semantic IDs are YOLO IDs plus one. Left and right follow the checkpoint labels.

| YOLO ID | Component | Pairs | IoU % | Dice % |
|---:|---|---:|---:|---:|
| 0 | left_lens | 150 | 93.44 | 96.12 |
| 1 | right_lens | 152 | 93.68 | 96.49 |
| 2 | left_rim | 152 | 73.50 | 83.46 |
| 3 | right_rim | 152 | 71.58 | 82.12 |
| 4 | bridge | 152 | 67.90 | 77.59 |
| 5 | left_temple | 114 | 78.00 | 85.71 |
| 6 | right_temple | 114 | 78.03 | 85.17 |
| 7 | left_hinge | 148 | 57.11 | 66.20 |
| 8 | right_hinge | 107 | 58.14 | 68.18 |
| 9 | left_nose_pad | 14 | 46.64 | 58.35 |
| 10 | right_nose_pad | 18 | 38.27 | 45.14 |

Predicted rims covered 1,542,742 of 82,752,552 corresponding reference lens pixels (1.86%). This quantifies intrusion into apertures without proving every rim forms a closed loop. Sunglasses pooled IoU was 55.44%, versus 78.20% for eyeglasses. See [semantic results](jigu11_semantic.json).

## Component influence and fallbacks

The controlled tests perturb one mask at a time with a fixed silhouette. Each lens changes the averaged lens measurements and vertices on both lenses and rims in the existing wire review builder. With a connected full silhouette, the other nine masks have no independent effect in this test. A disconnected pair could previously be scaled by just one lens. The new bilateral calculation uses nearby rim and hinge extents in that case. A second test varies each rim and hinge independently and checks lens width, bridge width and bridge vertices. This is a scale correction, with no independent hinge articulation.

Bridge width still follows the aperture gap. Side image edges drive arm estimates. Pad distance defaults to 60% of bridge width where pads are enabled. Separate bridge, temple and pad masks do not directly control their corresponding meshes. The wire previews have no pad meshes. Mask changes may also affect the combined silhouette, view selection or appearance. Release geometry influence cannot be established without confirmed measurements.

The existing V4 HingeReview specialist scored 50.91% left IoU (152 pairs) and 43.19% right (123). On side views, temple_trace inferred a starting point from the specialist's rim and arm masks and completed 28 of 76 nonempty arm attempts. Completion alone does not establish landmark accuracy. The V5 pad specialist ran on 38 catalog fronts using its centered, unmirrored 2:1 assumption. Left IoU was 28.66% (19 pairs), right 37.07% (18). These are separate diagnostic runs with different coverage and possible specialist training overlap. Neither specialist automatically replaces predictions. Small pad samples, weak hinges and the geometric pad assumption require review.


## Comparison design

The standalone historical Jigu model (`jigu.pt`, SHA-256 `f4d6819f28fd990baab87b3279615fff040475cfe1c00f7e06cb4c49dafe159b`) loaded with the repository's 192×96 PyTorch network at epoch 20. It scored 63.59% macro IoU over nine common foreground classes on the same 152 original masks. The 11-class checkpoint scored 74.60% on those nine. The historical network has no pad outputs. Its provenance identifies it as the standalone anatomy baseline. No separate version tag proves it is the requested V3 binary. The archived Hybrid V3 code remains available separately.

The multi-view trial selects the first five test IDs lexicographically in each category. Each product supplies four distinct photos, with manifest roles front, angled (perspective), side and folded. Hashes are checked against train and validation before inference. View classification itself was not tested here. Both runs use the repository pipeline with identical inputs. Only the checkpoint changes.

The production exporter required confirmation of frame width, lens width, lens height, bridge width and temple length for every product. No merchant measurements were fabricated. For internal previews the script captures the pre-confirmation estimates, segments the front again, fills the largest external contour of each lens, estimates frame and lens color and uses the existing wire_reference_v1 builder with a 0.75 contour blend. Opacity is a brightness heuristic. The review family is always geometric metal, even for acetate or sunglasses. It clips estimated dimensions to supported ranges and uses default hardware. These GLBs demonstrate different optical shapes and estimated proportions. They cannot establish matching construction, material, physical size or wearer fit.

The figures below are unconfirmed pipeline estimates in mm before the additional wire-family bounds. Each triple gives lens width / height / bridge width. The frame width assumption is 135 mm. See [trial records](jigu11_trials.json) for photo IDs, view counts, temple estimates, review dimensions and GLB hashes.

| Product | New | Six-class | Accepted views (new / old) | Meshes changed |
|---|---|---|---|---|
| 1034/pm1067 | 52.2 / 42.5 / 18.4 | 57.9 / 46.7 / 19.2 | 4 / 4 | 9 / 9 |
| 1106/pl8726 | 51.2 / 46.0 / 19.7 | 56.8 / 51.5 / 20.6 | 4 / 3 | 9 / 9 |
| 116/mt6606 | 48.4 / 46.9 / 23.2 | 54.6 / 52.7 / 25.8 | 4 / 3 | 9 / 9 |
| 1232/mt7614 | 50.5 / 44.3 / 16.9 | 58.4 / 51.3 / 18.3 | 4 / 3 | 9 / 9 |
| 1232/mt7615 | 50.9 / 44.7 / 16.6 | 57.3 / 50.2 / 17.8 | 4 / 4 | 9 / 9 |
| 116/spm0359 | 53.6 / 45.4 / 18.5 | 55.3 / 48.8 / 20.6 | 4 / 3 | 9 / 9 |
| 137/spl6210 | 56.2 / 48.1 / 16.3 | 58.5 / 50.9 / 18.0 | 4 / 4 | 9 / 9 |
| 164/luspl00883 | 55.9 / 44.3 / 16.1 | 56.9 / 48.3 / 21.2 | 4 / 4 | 9 / 9 |
| 222/luspl00880 | 53.3 / 43.2 / 19.2 | 55.6 / 49.3 / 23.8 | 4 / 3 | 9 / 9 |
| 289/lusmt00474 | 55.4 / 48.2 / 18.1 | 57.0 / 50.7 / 21.0 | 4 / 4 | 9 / 9 |

The 11-class model retained 40/40 views and the previous checkpoint retained 35/40. Before correcting the frame span, all ten six-class runs and five 11-class runs returned the same upper bounds of 62 / 56 / 28 mm. Neither set hit that triple after the correction. The earlier estimates are retained as before_span_fix. The six-class path can also benefit when its merged front rims are split into paired proposals. This finding identifies a scaling failure. It does not establish that the smaller estimates are accurate.

## Export and browser checks

* 10 new and 10 six-class review GLBs passed the existing export validation and Khronos glTF Validator error gate. The ten new sets of vertex positions were distinct. For each pair, all nine mesh POSITION buffers differed. A changed buffer only indicates a geometric difference, including changes propagated from common dimensions.
* The offline browser harness used Three.js GLTFLoader and WebGL in Chromium 149.0.7827.55. All 20 models rendered with 5,176 triangles each. The actual viewer pose functions hid all 20 review models as required by vto_approved=false. A separate synthetic eligible object passed three poses, face loss and reacquisition. No camera was opened. Live tracking, physical alignment, occlusion, tint fidelity and device performance remain unverified.
* Generated files live under `output/internal-review/jigu11/`. The local `output/internal-review/JIGU11-review.zip` includes both sets and trial.json. Generated reviews are excluded from Git by repository convention.

## Reproduction

From the integration checkout, with the master dataset extracted locally, the project Python dependencies, npm dependencies and Playwright with Chromium available, run the following. Use a fresh output folder for each trial. The optional historical and specialist checks need their existing local weights.

```powershell
python -m scripts.jigu_master.benchmark --master data/jigu-11-component-master --weights models/jigu_anatomy_11_best.pt --out reports/jigu11_semantic.json
python -m scripts.jigu_master.trial data/jigu-11-component-master
python -m scripts.jigu_master.historical data/jigu-11-component-master PATH_TO_JIGU_PT
python -m scripts.jigu_master.specialists data/jigu-11-component-master PATH_TO_JIGU_V5_FOLDER
node scripts/jigu_master/browser.cjs
python -m pytest -q
```

## Regression evidence

The first run had 199 passes and 16 failures. Fourteen failures were missing ignored template GLBs, one was a certificate byte mismatch after CRLF conversion, and one expected the default checkpoint to be six-class. The rerun used the supplied local template GLBs and exact Git bytes for the two certificate inputs. The baseline test now selects best.pt explicitly. A fresh checkout still needs those external template fixtures. The new LF rules preserve the certificate hashes on Windows.

The full rerun passed 228 tests and four subtests in 534.24 seconds. One existing synthetic bridge-width case emitted a clamp warning. The full run began before the final scale patch and additional tests. After that patch, 53 focused anatomy, multi-view and measurement tests passed, including all four disconnected-span checks. The additional semantic opening and ignore-label regression passed separately. These counts overlap.
