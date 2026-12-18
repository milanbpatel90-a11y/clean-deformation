# Jigu 11-Component — Beta Readiness Report

Date: 2026-12-17 · Branch: `feature/jigu-11-component-master-segmentation`

## What is ready

| Item | Status |
|---|---|
| Consolidated 11-component dataset | DONE — `Jigu-11-Component-Master` (999 usable + 1 quarantined), zip SHA-256 `7578c2ab…` |
| Dataset audit + comparison dashboards | DONE — `reports/jigu_master/*.html` |
| YOLOv8s-seg labels | DONE — 999 images, slab-decomposition preserves rim holes; per-component round-trip IoU ≥ 0.93 mean (see `yolo_conversion_report.json`) |
| Training notebook | DONE — `Jigu-YOLOv8s-Seg-Training.ipynb` (Colab GPU) |
| Pipeline integration | DONE (code) — schema gate + checkpoint path + class map; verified by tests |
| Regression suite | DONE — 211 passed |
| Trained checkpoint `jigu_anatomy_11_best.pt` | **MISSING — GPU training not run** |
| Segmentation benchmark | PENDING — requires checkpoint |
| E2E real-product GLB (20 products) | PENDING — requires checkpoint + merchant confirmation flow |
| Browser VTO verification | PENDING — requires GLB outputs |

## Blockers

1. **No CUDA GPU locally** (`torch 2.15.0+cpu`). 150-epoch training at
   imgsz 1280 is not feasible on CPU. Resolution: run the provided Colab
   notebook (exact steps in TRAINING_REPORT.md).
2. **Annotation ground truth is thin**: only 6 images carry adopted
   human-approved masks (v83 exports), 2 more have unadopted drafts.
   ~99% of the dataset is AI pseudo-labels (V2 proposals). Benchmark
   results must therefore be reported as "vs pseudo-label ground truth",
   not human-verified accuracy.
3. **Merchant-confirmation gate**: the automatic pipeline intentionally
   refuses to deform without `physically_measured`/`merchant_provided`
   evidence for most measurement fields. Beta E2E requires the merchant
   review flow (or physically measured inputs) — this is by design and was
   not weakened.
4. **Template coverage**: only `browline_orange` is production-approved;
   automatic template selection will reject most real products until more
   templates are certified.

## Recommended verdict path

- After GPU training: run benchmark.py on the test split, inspect
  per-component IoU vs the ≥ targets, then run the E2E procedure below.
- If mask mIoU ≥ ~0.75 and hinge/nose-pad IoU ≥ ~0.55 on pseudo-label GT,
  proceed to CONDITIONAL GO for a supervised beta (merchant confirmation
  retained). Production GO requires human-verified ground truth expansion.

## E2E procedure (post-training)

1. Install `models/jigu_anatomy_11_best.pt`; set
   `DEFIRM_YOLO_MODEL=models/jigu_anatomy_11_best.pt`.
2. For each of ≥20 test-split products (4 views each, view_roles
   front/perspective/side/folded): run
   `DeformationPipeline.run_from_multiple_images` with merchant-provided or
   physically measured fields (the confirmation gate stays on).
3. Validate each GLB with the Khronos validator (already wired in
   `review_generation.py`), render in the browser viewer, and compare
   front-view silhouette vs the product photo.
4. Record per-product success/failure in a real-product report; target
   ≥80% visual similarity on supported beta products using the documented
   silhouette-IoU method (not segmentation mIoU).
