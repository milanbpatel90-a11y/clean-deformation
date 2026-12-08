# Jigu YOLO and deformation progress checkpoint — 2026-12-08

Scope: preserve development history from the “Audit YOLO Segmentation Templates” discussion. This is an experimental checkpoint, not production approval or a replacement for the source manifest.

## Repository evidence inspected for this checkpoint

- Previous branch head: `a82ea9480d532489afb46cd22c09870d58042e93`.
- Main at inspection: `2a32101c3af74bdc6791f4e27d05dea6a13e4fb7`.
- 388 files under this directory before this checkpoint, including 25 notebooks.
- All 385 paths in SOURCE_MANIFEST.json were present in the Git tree and matched their declared byte sizes. This is a path/size check, not a recomputed SHA-256 verification.
- The manifest records checksums for 26 original source/input archives.
- Existing PR #3 archives this work; do not merge or deploy until separately reviewed.

## Development history

The following earlier experimental metrics are recovered from the conversation summary, not independently rerun or certified by this checkpoint. See the version-specific source, original reports and notebooks for definitions and reproducibility.

| Stage | Recovered outcome / decision |
|---|---|
| Initial synthetic YOLO | 148 training / 52 validation images; one eyewear class; not evidence of real-world accuracy. |
| Real dataset | 1,000 collected images, 3,000 draft masks, 400 flagged for review; unflagged does not mean approved. |
| V1 | 10/10 images, 58 candidate masks, five lens pairs; no verified annotations. |
| V2–V3 | Hybrid annotation improvements; detailed run metrics not recovered. |
| V4 | 79/80 images, 473 candidates, 39 hinge/nose-pad candidates. |
| V5 | 79/80 images, 253 retained masks, 76 lens apertures; 94 polygon-compatible masks. Preserve rim holes. |
| V6–V6.2 | Temple training, hard negatives and teacher-assisted corrections. |
| V6.3 | 40 manually reviewed reference images, 92 polygon operations, 2,113 vertices; 13 self-intersecting polygons across 12 images reported. Correct defects before accepting ground truth. |
| V7 | 72/72 images; view agreement 94.44%; matched IoU 56.54%; 21 temple centerlines. |
| V7.1 | 72/72 images; 30 centerlines; matched IoU 60.86%; fixed-20 IoU 57.81%; 0/18 production-ready. |
| V7.2 | 31 temple paths, 19 hinge-contact candidates, 25 ear-tip candidates; no verified hinges/anatomical identities; 19/19 cross-view matches rejected. |
| V7.3 | 72/72 images; 48 joint fits; median contour error 1.30% on fitting cases; 0/18 production-ready. |
| V7.4–V7.8 | Mesh constraints, precision contours, catalog validation, front-guided and image-driven reconstruction; source archived. |
| V7.9–V7.9.2.1 | Face tracking, stabilization, paired tracking and benchmark-button fix; source archived. Desktop stationary metrics are not a substitute for dynamic/mobile and fit validation. |
| V8 | Generalized reconstruction; source archived. |
| V8.1 | 35/35 diagnostic GLBs generated; 33/35 correct views; reported outer-frame overlap 73.69%; physical accuracy unverified. |
| V8.2 | Archive README reports 41/43 diagnostic exports, one guided; physical accuracy unverified. |
| V8.3 | Structural reconstruction and reviewed-data YOLO training preparation, 49 products / 196 images. |
| V8.3.1 | Latest automatic annotation and trainer-compatible review workflow; see committed summary below. |

## Latest committed evidence

Source: [V8.3.1 summary](v0831/executed/review831/summary.json).

- 196 images with neutral regions; 123 images with anatomical proposals (prior: 48).
- 0 approved annotations; 0 external-inference images.
- Four view buckets of 49 images each: anatomical proposals 49, 33, 0 and 41 respectively. The zero-coverage view is a specific blocker.
- Class IDs 10 and 11 have zero image coverage in the summary. Do not infer their anatomical names without checking the class mapping.
- Archive README reports 11 previously passed data-integrity tests; not rerun in this checkpoint.
- More proposals do not establish better segmentation accuracy.

## Continue from here

1. Reassemble original licensed inputs in a private workspace; preserve their source hashes and product/view identities.
2. Run SAM3 and GlassesDetector GPU inference using the [V8.3.1 notebook](notebooks/Jigu_V831_SAM3_GlassesDetector.ipynb). Keep fallback proposals distinct from external inference.
3. Review/correct masks using [trainer-compatible review UI](v0831/ready_ui/review83/index.html); approve only after checking component identities, occlusion, thin structures, holes and polygon integrity. Resolve missing view/class coverage.
4. Freeze the class mapping and split by physical product identity; prevent near-duplicate or synthetic derivative leakage.
5. Run the [reviewed YOLO training notebook](notebooks/Jigu_V83_Reviewed_YOLO_Training.ipynb) only when its data gate passes. Conversation-recovered proposed settings: yolo26n-sem.pt, epochs 60, imgsz 1024, batch 2, seed 83, fliplr 0, mosaic 0; verify against the notebook and installed model support before execution.
6. Record training outputs and evaluate on untouched real products, by class/view, including mask IoU, thin-structure recall, topology and left/right identity.
7. Validate multiview correspondence and metric calibration against independent physical measurements, then integrate the model into the existing deformation engine.
8. Verify GLB geometry, hinge/temple alignment, lens fit, appearance and browser VTO on real products and target devices before production sign-off.

## Artifact boundary

This is a public repository. Keep third-party catalog imagery, input ZIPs, masks, checkpoints, generated GLBs, personal webcam measurements and any credentials outside Git unless explicitly licensed and cleared for public redistribution. Original executed reports and review/input packages remain separate; the source archive alone does not reproduce all experiments. No new training, GPU inference, physical validation or tests were executed in this checkpoint. No production routes, main branch, deployment or runtime behavior were changed.

See [source manifest](SOURCE_MANIFEST.json) and [archive README](README.md).
