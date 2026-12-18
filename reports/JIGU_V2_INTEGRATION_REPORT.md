# Jigu V2 — 11-Component Segmentation Integration Report

Branch: `feature/jigu-v2-11-component-integration`
Date: 2026-12-16

## Verdict: **NO-GO for V2 11-component beta** — trained checkpoint missing

The complete V2 checkpoint does not exist in this repository, its branches,
worktrees, or anywhere on this machine. What exists is documented below with
executable evidence. No weights were fabricated and no older model was renamed
to V2.

## Task 1 — Checkpoint recovery (executed, real evidence)

Scanned: repo `models/`, all `runs/` weights on every local branch
(`origin/feature/clean-deformation-stabilization` included), `.worktrees/`,
and 82 `.pt/.pth` files across the user profile. Reproduce with:

```
python scripts/verify_v2_checkpoint.py   # exit code 2 = no V2 checkpoint
```

Full machine-readable output: `reports/v2_checkpoint_scan.json`.

| Artifact | SHA-256 | Classes | Verdict |
|---|---|---|---|
| `models/best.pt` (identical copies in all worktrees/branches) | `deac564e059649d38bce235539818e96c0c257a9a6e9c59cff821aaa96fb2155` | 6: `eyewear_rim, eyewear_temple, bridge, left_lens, right_lens, nose_pad` | Trained YOLOv8n-seg, 2026-06-24, imgsz 640 — **not V2** |
| `yolov8n-seg.pt` | `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c` | 80 COCO classes | Stock pretrained base |
| `runs/segment/**/best.pt` (stabilization branch) | varies | 1: `eyewear` | Single-class silhouette model |
| `~/Downloads/jigu.pt`, `jigu (1).pt` | `f4d6819f28fd990b…` | custom dict `{state, epoch, miou}` | Non-ULtralytics experiment checkpoint (mIoU 0.776), not loadable as a detector |
| `~/Downloads/Jigu-Nosepad-V5/**/epoch*.pt`, `*.torchscript` | — | pad specialist (left/right pads only, front view only) | Specialist model, not 11-component |
| `~/Downloads/Jigu-V8-CUDA-Review/folded.pt` | — | pixel-MLP ensemble + `gate.joblib` | Heuristic bridge/temple classifier, not segmentation |
| `annotations/jigu-v2/masks-*.zip`, `~/Downloads/Jigu-V2/masks/` | — | 11-class **mask PNGs** | V2 annotation proposals only — `Readme.txt` states explicitly: *"No training or new segmentation model weights are included."* |

**Exact missing artifact:** a trained segmentation checkpoint whose class list
covers the 11 wearer-resolved V2 components (left/right lens, rim, temple,
hinge, nose pad + bridge). The V2 mask proposals in `annotations/jigu-v2/`
(1,000 photos / 250 products, IDs 0–11 + 255) are the training data candidate,
but no `best.pt`/equivalent was ever produced from them on this machine.

**Empirical check of `models/best.pt`:** on 20 Jigu-V2 catalog photos the model
emitted 27 detections, **all `eyewear_rim`** — it never fired `left_lens`,
`right_lens`, `bridge`, `eyewear_temple`, or `nose_pad` even at conf ≥ 0.25.
On all 18 `test_images/test_*.jpg` it produced zero detections.

## Task 2 — Canonical schema (implemented)

`backend/segmentation/anatomy_schema.py` implements the V2 contract:
IDs 1–11 + background/ignore, wearer-relative left/right, and an explicit
checkpoint-class → annotation-ID map (`BEST_PT_CLASS_MAP` for the 6-class
checkpoint, `V2_CLASS_MAP` for a future true V2 checkpoint). `build_class_map()`
selects the correct map from the model's actual class labels; unknown labels
are ignored, never guessed.

## Task 3 — Segmentation inference (implemented, honest provenance)

`backend/segmentation/anatomy_segmenter.py`:

- Per-instance confidence filtering **before** mask combination.
- Masks returned at original resolution/orientation (nearest-neighbour resize).
- `ai_detected` contains only classes the checkpoint actually emits with
  wearer-resolved identity (for `best.pt`: `left_lens`, `right_lens`, `bridge`).
- Unpaired classes (`eyewear_rim`, `eyewear_temple`, `nose_pad`) are split
  geometrically into wearer sides and reported as `geometry_proposed` — never
  as AI detections.
- Components with no evidence are `unavailable`, not fabricated.
- `supports_full_v2` is `False` for the current checkpoint.

## Task 4 — Multi-view integration (implemented)

`backend/segmentation/multi_view.py::fuse_views()` fuses per-view
`AnatomyObservation`s: per-component best observation wins (AI confidence
first, then mask area), wearer left/right identity is carried by annotation ID
and never re-derived from view, provenance and source view are recorded per
component.

## Task 5 — Deformation integration (additive, no regressions)

`backend/pipeline/deformation_pipeline.py` now runs `segment_anatomy()` after
the existing segmentation stage, merges per-side masks (`left_rim`,
`right_temple`, `left_hinge`, …) into `components` without overwriting legacy
keys, and reports `ai_detected_components` / `geometry_proposed_components` /
`unavailable_components` / `supports_full_v2` in the pipeline report. The
anatomy layer is wrapped so it can never break the base pipeline. Template
selection, materials, GLB export and VTO paths are untouched.

## Task 6 — Real-image benchmark (executed)

`scripts/run_v2_inference_benchmark.py` ran real inference (no mocks):

- `test_images/` (18 product photos): **0 detections** on every image —
  overlays in `reports/v2_inference/*_anatomy.png`, JSON in
  `reports/v2_inference/benchmark_results.json`.
- Jigu-V2 catalog sample (8 photos, `reports/v2_inference/jigu_sample/`):
  4 images produced `left_rim`/`right_rim` **geometry proposals** from
  `eyewear_rim` detections; 4 produced nothing. ~110–760 ms/image (CPU).

10 unseen products × 4–5 views × full photo→GLB→VTO evaluation was **not**
possible: the checkpoint cannot detect lenses/bridge/temples/pads, so the
pipeline cannot produce meaningful measurements, and the merchant-confirmation
gate correctly blocks GLB export (verified: pipeline runs through segmentation
→ classification → measurement, then stops at `require_confirmation` as
designed). No GLB was generated from real inference; claiming one would be
fabrication.

## Task 7 — Beta acceptance scorecard

| Criterion | Status |
|---|---|
| Correct checkpoint identity verified | ✅ `best.pt` = 6-class, hash recorded; V2 checkpoint proven absent |
| All 11 components supported by inference interface | ✅ Interface supports all 11; checkpoint supplies ≤3 AI + geometry proposals |
| Missing/invisible components handled | ✅ `unavailable` set, never fabricated |
| Automatic image-to-GLB without manual annotation | ❌ Blocked — insufficient detections; confirmation gate works as designed |
| 90% visual similarity | ❌ Not measurable — no valid V2 model |
| Zero GLB validation errors | ⚠️ No new GLB produced; existing gltf-validator env issue pre-dates this change |
| No regression | ✅ 7/7 new tests pass; pipeline import + measurement tests pass |

## Files added/modified

- `backend/segmentation/anatomy_schema.py` (new)
- `backend/segmentation/anatomy_segmenter.py` (new)
- `backend/segmentation/multi_view.py` (new)
- `backend/pipeline/deformation_pipeline.py` (modified — additive anatomy stage)
- `scripts/verify_v2_checkpoint.py` (new)
- `scripts/run_v2_inference_benchmark.py` (new)
- `tests/test_anatomy_v2.py` (new — 7 tests, all pass)
- `reports/v2_checkpoint_scan.json`, `reports/v2_inference/` (evidence)

## Remaining blockers

1. **Missing artifact:** trained 11-class V2 checkpoint. Required input: the
   `annotations/jigu-v2` mask set (or reviewed equivalent) used to train a
   segmentation model emitting the 11 wearer-resolved classes. Once provided,
   drop it at `models/best.pt` (or `DEFIRM_YOLO_MODEL`) — `build_class_map()`
   auto-detects the V2 schema and `supports_full_v2` flips to `True`.
2. `models/best.pt` empirically detects only `eyewear_rim` on catalog images —
   even the 6-class contract is not met in practice.
3. Repo `test_images/*.jpg` yield zero detections (pre-existing; unrelated to
   this change).
4. gltf-validator (`node_modules/gltf-validator`) absent — GLB validation in
   `review_generation.py` fails in this environment (pre-existing).

## Recommendation

**NO-GO** for beta. The integration layer is complete and honest — it will
consume a real V2 checkpoint correctly the day one exists — but shipping now
would mean 8 of 11 components are geometry guesses and lenses/bridge/temples
are frequently absent entirely.
