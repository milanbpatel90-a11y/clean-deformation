# Jigu 11-Component Master — Integration Report

Branch: `feature/jigu-11-component-master-segmentation`
Date: 2026-12-17

## Canonical schema (verified against repository)

Source of truth: `backend/segmentation/anatomy_schema.py` — the V2 contract.

| Annotation ID | Component | YOLO class index |
|---:|---|---:|
| 1 | left_lens (wearer left) | 0 |
| 2 | right_lens | 1 |
| 3 | left_rim | 2 |
| 4 | right_rim | 3 |
| 5 | bridge | 4 |
| 6 | left_temple | 5 |
| 7 | right_temple | 6 |
| 8 | left_hinge | 7 |
| 9 | right_hinge | 8 |
| 10 | left_nose_pad | 9 |
| 11 | right_nose_pad | 10 |
| 0 / 255 | background / unknown-ignore | n/a |

Wearer-relative left/right is preserved end-to-end: annotation IDs carry
identity, `multi_view.fuse_views` never re-derives side from image position,
and geometry-proposed splits are only applied on documented
`unmirrored_front_photo` views.

## Checkpoint loading

- `GlassesSegmenter` resolves models in order:
  `DEFIRM_YOLO_MODEL` → `models/best.pt` → `models/jigu_anatomy_11_best.pt`
  → `models/glasses_seg.pt` → `runs/segment/train/weights/best.pt`.
- The schema gate (`_schema_supported`) was extended to accept the canonical
  11-class V2 label set in addition to the legacy 6-class set and `eyewear`.
  Unknown label sets are still rejected; both wearer-resolved lens classes
  remain mandatory.
- `models/best.pt` (6-class, SHA-256 `deac564e…`) is **not overwritten** —
  rollback is preserved. The 11-class checkpoint is opt-in via
  `DEFIRM_YOLO_MODEL=models/jigu_anatomy_11_best.pt` (or by removing best.pt).
- `build_class_map()` auto-selects `V2_CLASS_MAP` (all 11 classes `ai`
  provenance) when the checkpoint emits every wearer-resolved name.

## Pipeline consumption (verified in code)

- `DeformationPipeline.run_from_multiple_images` runs **one** YOLO inference
  per accepted photo (`segmenter.infer`) shared by the legacy segmenter and
  `AnatomySegmenter.segment_anatomy` — no duplicate inference.
- `_merge_anatomy_components` merges anatomy masks into legacy components
  only when evidence quality (confidence, then area) is strictly higher;
  empty/low-quality anatomy masks never overwrite stronger evidence, and
  per-component provenance is recorded under `anatomy_provenance`.
- `fuse_views` selects the most reliable observation per component with
  view-relevance weighting; unresolved orientation and unavailable
  components are reported, never fabricated.
- `backend/measurement/extractor.py` consumes `components` (incl.
  temple/hinge/nose-pad masks where present) for measurements; measurement
  provenance distinguishes `merchant_provided`, `physically_measured`,
  `projected_lens_masks`, `estimated_from_side`, `assumed`.
- `require_confirmation` merchant gate is unchanged and still enforced.
- Template selection (`TemplateMatcher`) only accepts production-approved
  templates with safe-range-checked measurements.

## Status per component

| Component | Mask → pipeline path | Status |
|---|---|---|
| left/right lens | anatomy → components → lens contour, measurements | wired (needs trained ckpt) |
| left/right rim | anatomy → components → rim geometry | wired |
| bridge | anatomy → components → bridge_width | wired |
| left/right temple | anatomy → components → temple_length/curve | wired |
| left/right hinge | anatomy → components (hinge masks delivered; dedicated hinge geometry consumption is limited to existing deformers) | delivered, partial consumer |
| left/right nose pad | anatomy → components → nose_pad_distance/angle/height | wired |

## Smoke evidence (existing 6-class checkpoint)

`run_from_multiple_images` on a held-out test product executed segmentation
→ anatomy observations → multi-view fusion → measurement fusion, then
stopped at the designed merchant-confirmation / template-compatibility
gates (measurements from the legacy 6-class model are uncalibrated for this
catalog). No gate was weakened; the run was repeated with the confirmation
gate bypassed **only inside a throwaway smoke script** to confirm the code
path reaches template matching. GLB export itself is covered by the
regression suite (`test_replacement_frames`, `test_temple_repair`,
`test_phase4_reconstruction` — all passing after `npm install` restored
`gltf-validator`).

## Pending

- `models/jigu_anatomy_11_best.pt` does not exist yet (no local CUDA).
  Training must run via `Jigu-YOLOv8s-Seg-Training.ipynb` on Colab GPU;
  continuation steps are in `TRAINING_REPORT.md`.
