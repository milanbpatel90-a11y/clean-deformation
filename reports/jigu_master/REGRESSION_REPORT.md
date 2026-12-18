# Jigu 11-Component — Regression Report

Date: 2026-12-17 · Branch: `feature/jigu-11-component-master-segmentation`
Command: `python -m pytest tests/ -q`

## Result

**211 passed, 1 skipped, 4 subtests passed** in ~292 s. Zero failures.

The single skip is `test_trained_checkpoint_identity_if_present`
(`tests/test_jigu_master_dataset.py`) — it skips because
`models/jigu_anatomy_11_best.pt` does not exist yet (training blocked
on GPU, see TRAINING_REPORT.md). It will activate automatically once the
checkpoint is installed.

## Environment repairs made during verification (no test weakening)

Two pre-existing environment gaps caused failures unrelated to this work:

- `python-fcl` missing → `test_hinge_review` error. Installed
  `python-fcl==0.7.0.11` (declared in `requirements-review.txt`).
- `node_modules/gltf-validator` missing → 25 GLB-validation failures.
  Ran `npm install` (declared in `package.json`).

After both installs the entire suite passes. No test was deleted, disabled
or had assertions weakened.

## New tests added (`tests/test_jigu_master_dataset.py`, 14 tests)

- Schema gate accepts V2 11-class / legacy 6-class, rejects unknown/empty.
- `build_class_map` resolves all 11 classes with `ai` provenance.
- Review-export mask decoding (channel-0 labels, 255 ignore, upscaling).
- YOLO conversion: solid component, ring hole preservation via slab
  decomposition (IoU > 0.85 vs ~0.60 filled-disc baseline), disjoint
  regions stay separate instances, tiny specks dropped, 255 excluded from
  IoU domain, all-11-class coverage, per-class rasterization layers.
- Checkpoint identity test (activates when weights are installed).

## Dataset integrity verified

- 1000/1000 source images SHA-256 match `Jigu-V2-index.csv`.
- 1000/1000 V2 masks and 1000/1000 V1 previous masks hash-verified.
- Splits: train 699 / val 148 / test 152 usable images over
  175 / 37 / 38 products (real_000563 quarantined — rejected annotation
  gate). Zero product leakage, zero cross-split duplicates.
