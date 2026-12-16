# JIGU TASK 01 — Anatomical Segmentation Integration Repair

Branch: `fix/jigu-multiview-anatomy-integration` (base: `feature/jigu-v2-11-component-integration`)
Date: 2026-12-16

## Before / after execution flow

**Before**
- `run_from_multiple_images()` ran only the legacy `GlassesSegmenter.segment()`;
  `AnatomySegmenter` was never invoked for merchant photo sets.
- `_merge_anatomy_components()` used `setdefault`-style insertion — anatomy
  masks could never replace weaker legacy evidence, provenance was not kept.
- `segment_anatomy()` applied the unmirrored-front-photo left/right split to
  **every** view, including side/top/folded photos.
- `to_legacy_components()` omitted hinge IDs 8/9.
- Anatomy failures were swallowed by a bare `except` with no diagnostics.
- `segment()` + `segment_anatomy()` each ran the YOLO model → duplicate
  inference per image.

**After**
- One `segmenter.infer(img)` per photo feeds both `segment(results=...)` and
  `segment_anatomy(results=...)` — no duplicate model calls (verified by test:
  `model.calls == infer_calls`).
- Every accepted photograph runs canonical anatomy segmentation with its
  classified/assigned view label; rejected views are recorded with reasons.
- `_merge_anatomy_components()` is evidence-based: AI-confidence-dominated
  quality score decides replacement; empty/lower-quality masks never
  overwrite; `component_detections` and `anatomy_provenance` stay consistent.
- Unpaired-class side splitting only runs on `view == "front"`; other views
  keep evidence in `unpaired_masks` and mark targets
  `unresolved_orientation` — wearer identity is never guessed.
- `fuse_views()` picks the best observation per component weighted by
  view relevance (front→lens/rim/bridge/pads, side→temple/hinge, top→opening),
  preserves provenance/confidence/source view, and never merges pixel masks
  across camera views.
- Full diagnostics in `result["anatomy"]` and the pipeline report: model
  identity, checkpoint classes, schema-vs-detection separation, per-view
  AI/geometry/unavailable/unresolved components, rejected views, fused
  component sources, and anatomy errors.

## Files modified

- `backend/segmentation/segmenter.py` — `infer()` + optional `results=` on
  `segment`/`segment_detailed`/`_segment_yolo` (backward compatible).
- `backend/segmentation/anatomy_schema.py` — `LEGACY_COMPONENT_NAMES` (incl.
  hinges 8/9), `STATUS_*` constants, extra checkpoint label aliases, new
  `AnatomyObservation` fields (`unpaired_masks`, `component_status`,
  `orientation_assumption`).
- `backend/segmentation/anatomy_segmenter.py` — view-aware side resolution,
  per-component statuses, `results=` reuse, hinge-inclusive legacy mapping.
- `backend/segmentation/multi_view.py` — view-affinity weighting, component
  statuses, unresolved set, rejected-view passthrough.
- `backend/pipeline/deformation_pipeline.py` — dedup inference, per-view
  anatomy in `run_from_multiple_images`, evidence-based merge, fused anatomy,
  `_anatomy_report` diagnostics in both entry points.
- `backend/measurement/extractor.py` — guard against `None` detection
  confidence in lens-mask scoring.
- `tests/test_anatomy_v2.py` — updated provenance vocabulary expectation.
- `tests/test_anatomy_multiview.py` — **new**, 14 tests (synthetic fixtures,
  labeled as such; they prove wiring, not real-image accuracy).
- `reports/JIGU_TASK_01_INTEGRATION_REPAIR.md` — this report.

## Actual test results

- `tests/test_anatomy_multiview.py` + `tests/test_anatomy_v2.py`: **21/21 pass**.
- Coverage of the 12 required proofs:
  1. anatomy invoked per accepted view — `test_multiview_pipeline_runs_anatomy_per_accepted_view`
  2. higher-quality evidence replaces legacy — `test_anatomy_ai_replaces_inferior_legacy_mask`
  3. empty masks cannot overwrite — `test_empty_anatomy_mask_cannot_overwrite`
  4. wearer-relative orientation preserved — `test_split_for_pair_assigns_two_sides`, `test_to_legacy_components_includes_hinges`
  5. side views skip front assumption — `test_side_view_does_not_apply_front_orientation_assumption`
  6. missing/occluded not fabricated — `test_missing_components_are_unavailable_not_fabricated`
  7. masks influence measurements — `test_anatomy_masks_change_extracted_measurements`
  8. measurements reach deformation context — `test_multiview_pipeline_records_diagnostics_and_provenance` (captures `DeformationContext.measurements`)
  9. fusion preserves provenance — `test_fuse_views_prefers_relevant_view_and_keeps_provenance`
  10. failures produce diagnostics — `test_anatomy_failure_is_reported_not_silent`
  11. 6-class checkpoint not full V2 — `test_six_class_checkpoint_never_reported_as_full_v2`
  12. regression — suite below + unchanged public API signatures

- Full suite `pytest tests -q`: **165 passed, 28 failed, 5 errors** — every
  failure is environmental and pre-existing: `gltf-validator` node module
  absent (`review_generation.py`, temple/replacement-frame tests) and
  `python-fcl` absent (`test_hinge_review.py`, collision checks). None touch
  segmentation, measurement, or the modified pipeline paths.
  `tests/video_extraction`, `test_fusion`, `test_measurement_accuracy`: all pass.

## Evidence anatomy is connected end-to-end

- Per accepted photo: `infer()` → `segment(results)` → `segment_anatomy(view, results)` → `_merge_anatomy_components` → `extract_from_images(components=...)` → `MeasurementFuser.fuse` → `apply_calibration` → `require_confirmation` (gate preserved) → template match → `DeformationContext.measurements` → `MeshDeformer.deform` → GLB export.
- `extractor.py` consumes `components["left_lens"/"right_lens"]` bounding boxes
  to set `lens_width`, `lens_height`, `bridge_width` with evidence
  `projected_lens_masks` + segmentation confidence (synthetic test proves
  different masks → different measurements).
- `anatomy_provenance` records per-component annotation ID, provenance,
  confidence, source view, and whether legacy evidence was replaced.

## Remaining blockers

- **Trained 11-class V2 checkpoint still missing** (separate task). Current
  `models/best.pt` is 6-class and empirically fires only `eyewear_rim`;
  `supports_full_v2_schema` correctly reports `False`.
- Environmental: `gltf-validator` (node) and `python-fcl` not installed —
  pre-existing suite failures unrelated to this repair.
- No commercial/beta readiness is claimed; integration tests use synthetic
  fixtures and prove wiring only.
