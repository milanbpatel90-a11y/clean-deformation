# Jigu 11-Component Master — Final Acceptance Report

Date: 2026-12-17 · Branch: `feature/jigu-11-component-master-segmentation`

## Verdict: **CONDITIONAL GO** — dataset + pipeline ready; training and
model-dependent validation blocked on GPU.

## Master dataset selection

**Jigu-V2 was selected as the master** because it is the only recovered
package containing the complete canonical 11-component schema at original
resolution (2400×1200) for all 1,000 catalog photographs, with per-image
SHA-256 provenance and product-separated splits. All 1,000 image and mask
hashes verified.

## What was recovered from each version

| Source | Contents | Used for |
|---|---|---|
| Jigu-V2 (+ repo `annotations/jigu-v2`) | 1,000 full-schema masks, index, images | **Master base (all components)** |
| Jigu-V2 `previous/` = Jigu-1000-drafts | 1,000 V1 masks | Evidence only; per-class pixel deltas recorded (V2 changed every class, ±millions of px) |
| `jigu_v83_reviews*.json` | 7 human **approved** masks (1000×500) | Adopted for 6 images (real_000001/2/5/561/562 + 564 rejected on alignment); real_000563 kept quarantined (rejected gate) |
| `jigu_phase2a_reviews*.json` | 7 human **draft** masks | Evidence only — unapproved; 2 show zero lens overlap (suspect alignment) |
| Jigu-Nosepad-V5 | 250 fused front masks, 250 pad refs, 40 blindpads | Pad agreement audit: 122 agree / 26 conflict / 24 V5-only candidates — **not merged** (no human GT) |
| Jigu-V9 / V9-CUDA-Verified | ~50 folded-view binary pad masks | Presence audit: 16 pad candidates where V2 has none — flagged, not merged (unpaired, unverified) |
| Jigu_V831/V83 review kits | 196-image proposal set | 0 approvals — proposals only |
| Jigu-Review-Copies | GLB template review copies | Not annotation data |

## Dataset counts (actual, verified)

- Usable: **999 images** — train 699 / val 148 / test 152 over
  **175 / 37 / 38 products** (expected 700/148/152; one image quarantined).
- Quarantined: **1** — `real_000563` (HUMAN_APPROVED_REJECTED_GATE,
  false label on ambiguous side view).
- Conversion quarantine candidates: **6** flagged in
  `quarantine_candidates.csv` — all are sub-60 px hinge specks or
  pad/rim boundary cases (round-trip IoU 0.41–0.65); labels retained,
  flagged for review rather than silently corrupted.
- Human-verified annotations: **6 adopted** (v83 approved), 2 draft-only.
  The remaining ~993 are AI pseudo-labels — reported honestly, not
  represented as human-verified.

## Annotation quality (round-trip, not accuracy)

Per-component polygon→mask IoU (999 images): lenses ~0.995, rims ~0.972
(slab decomposition preserves lens apertures), bridge ~0.981, temples
~0.978, hinges ~0.977, nose pads ~0.935. Tiny components <8 px and
annotation specks are dropped and counted (6,395 + 1,888 instances).

## Trained checkpoint

**None — training blocked on GPU.** `jigu_anatomy_11_best.pt` must be
produced by `Jigu-YOLOv8s-Seg-Training.ipynb` on Colab (steps in
TRAINING_REPORT.md). No weights were fabricated.

## Integration status

All 11 components are wired: schema gate accepts the V2 label set,
`build_class_map` resolves wearer-resolved `ai` provenance,
`DEFIRM_YOLO_MODEL`/`models/jigu_anatomy_11_best.pt` loading path added,
`models/best.pt` preserved for rollback, one-inference-per-image reuse,
provenance/confidence propagation, unavailable-component reporting, and
merchant-confirmation gates all verified by code review + tests.
Hinge masks reach `components`; dedicated hinge *geometry* consumption is
limited to existing deformers (honest partial coverage).

## E2E / GLB

Smoke run executed the full code path (segmentation → anatomy → fusion →
measurements → template gate) on a held-out product; it stopped at the
designed merchant-confirmation and template-compatibility gates with the
legacy 6-class checkpoint. Real-product GLB generation with the 11-class
model is pending training. GLB export/Khronos validation is covered by the
passing regression suite.

## Regression

**211 passed, 1 skipped** (checkpoint-identity test activates when weights
exist). Environment deps restored (`python-fcl`, `gltf-validator`); no
tests weakened.

## Deliverables

| Deliverable | Location |
|---|---|
| `Jigu-11-Component-Master.zip` | `artifacts/jigu_master/` (76.5 MB, gitignored) SHA-256 `7578c2ab…` |
| Dataset Audit HTML | `reports/jigu_master/Jigu-11-Component-Dataset-Audit.html` |
| Annotation Comparison HTML | `reports/jigu_master/Jigu-11-Component-Annotation-Comparison.html` |
| Training notebook | `Jigu-YOLOv8s-Seg-Training.ipynb` |
| Benchmark HTML | pending checkpoint (`scripts/jigu_master/benchmark.py --html`) |
| `jigu_anatomy_11_best.pt` | pending GPU training |
| Manifests/provenance | `data/jigu-11-component-master/manifests/` + zip |
| Reports | `reports/jigu_master/*.md`, `consolidation_report.json`, `yolo_conversion_report.json` |

## Remaining blockers

1. GPU training (Colab) — exact procedure documented.
2. Human ground-truth coverage (6/999 images) — beta metrics will be vs
   pseudo-labels; expand review exports for production claims.
3. Merchant-confirmation flow required for automatic deformation.
4. Single production-approved template limits automatic selection.

## Git

- Branch: `feature/jigu-11-component-master-segmentation`
- Base: `fix/jigu-multiview-anatomy-integration` + task02 verification
  (`b5816fc`)
- Commits: see `git log` (dataset pipeline, schema gate, reports)
