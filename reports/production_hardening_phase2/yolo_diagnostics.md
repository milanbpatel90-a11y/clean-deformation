# Real-image segmentation

The default six-class CPU checkpoint returned rim masks on 7 of 10 primary product photographs at confidence 0.25. It returned no bridge, lens, temple or nose-pad masks at that threshold. The pipeline accepted at least one view for seven reference groups. It produced zero merchant models. These are detection counts. No hand-labelled real masks were available for calculating precision, recall or mask IoU.

| Checkpoint | Class schema | Photos detected at 0.25 | Photos detected at 0.01 |
|---|---|---:|---:|
| models/best.pt | Six eyewear components | 7 | 10 |
| runs/segment/train/weights/best.pt | Eyewear silhouette | 6 | 10 |
| runs/segment/runs/segment/eyewear_seg/weights/best.pt | Eyewear silhouette | 1 | 10 |

At 0.01 the six-class checkpoint returned 228 rim and 51 temple instances across ten images. It still returned no lenses, bridges or pads. The schema combines both temples, which prevents a direct left/right temple score. The runtime keeps its existing confidence threshold. The three synthetic smoke failures did not establish a missing checkpoint. The default model is eyewear-specific and has weak anatomical coverage on these photographs. The exact training history behind the weights remains unverified. Per-image scores are in checkpoint_pilot.json, in pilot_manifest.json order. The previous segmentation_weights.json contains checkpoint digests and class mappings.

OpenCV supplies BGR input. The PIL reader explicitly converts RGB to BGR. Native-resolution masks from the model preserve the original image coordinate system after inference letterboxing. The loader rejects incompatible segmentation checkpoints, and a silhouette-only model reports that semantic components are unavailable.

The local dataset has 148 training and 52 validation label files with 253 polygons, all class 0. The bundled single-class dataset YAML labels this class eyewear. The six-class YAML labels class 0 eyewear_rim and specifies a stale absolute dataset path. Reusing those polygons as component labels would mislabel silhouettes. No six-class retraining was performed. Use product-disjoint train/validation image sets with component polygons and run `python -m scripts.train_eyewear_components DATASET` to check class coverage. Add `--train` for the seeded CPU training run. Representative held-out real products with independent human masks are required to score component reliability.
