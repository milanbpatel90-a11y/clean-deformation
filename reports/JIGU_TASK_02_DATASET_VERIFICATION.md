# JIGU TASK 02 — Dataset verification and consolidation report

Date: 2026-12-17
Branch: `fix/jigu-multiview-anatomy-integration` (Task 01 repair branch)
Script: `scripts/verify_jigu_v2_dataset.py` (read-only against annotation packages)
Deliverables directory: `reports/jigu_task02/`

## Executive summary

- **One canonical 11-component annotation set exists**: the Jigu-V2 mask
  proposals (1,000 photographs / 250 products). All integrity checks pass:
  hashes, dimensions, class IDs, image↔mask pairing, split isolation.
- **No human-verified 11-class masks exist.** Every row is
  `draft_status=UNREVIEWED`. `source_status` records *prior-version*
  evidence only and does not approve the current mask (per the package
  README). Treat all 1,000 masks as **AI-generated proposals pending
  human review**.
- The earlier V1 draft masks survive unchanged under
  `Jigu-V2/previous/` and `Jigu-1000-drafts/masks/` (byte-identical,
  1000/1000). They are superseded proposals, not competing verified
  annotations.
- Jigu-V4 / V8 / V9 packages are **specialist model diagnostics**
  (rim topology model, folded-view pad model), not 11-class annotation
  sets. Their CSVs score model outputs against these same masks.
- Product-level splits are intact: **175 train / 37 val / 38 test
  products** (700 / 148 / 152 photographs), zero leakage.
- YOLO conversion pilot (48 stratified samples): lenses, bridge, hinges,
  temples and pads round-trip at IoU ≥ 0.94. **Rims are annular and lose
  their lens apertures** under single-polygon-per-instance conversion
  (mean IoU ≈ 0.58). This is a real topology constraint for
  YOLOv8s-seg that must be resolved before full conversion.

## Task 1 — Annotation package inventory

| Package | Contents | Verdict |
|---|---|---|
| `~/Downloads/Jigu-V2/` | `images/` 1000 JPG, `masks/` 1000 PNG (V2), `previous/` 1000 PNG (V1), `Jigu-V2-index.csv`, `review.json`, `Jigu-Review.html` | **Canonical V2 set** |
| `annotations/jigu-v2/` (repo) | `index.csv` + `masks-01..10.zip` | Byte-identical index; `verify.py` re-verified all 1,000 mask hashes against the index — PASS |
| `~/Downloads/Jigu-1000-drafts/` | `masks/` 1000 PNG + `index.csv` + previews | V1 drafts; `mask_sha256` values equal V2 `previous_mask_sha256` for all 1,000 rows |
| `Jigu-V2/previous/` | 1000 PNG | Byte-identical to Jigu-1000-drafts masks (1000/1000 sha256 match) |
| `Jigu-V4.zip`, `Jigu-V4-Verification.csv`, V4 notebooks | rim-topology model code, predictions npz, benchmark HTML | Model artifact, not annotations |
| `Jigu-V8-CUDA-Review`, `Jigu_V8_*` | folded.pt diagnostics, VTO demo | Model artifact |
| `Jigu-V9.zip`, `Jigu-V9-CUDA-Verified.zip`, comparison CSVs | folded-view **nose-pad** specialist (`folded.pt`, pad gate), rescored outputs | Model artifact; `cuda9/index.csv` is a copy of the V2 index used for scoring reference |
| `Jigu-Nosepad-V5`, `Jigu-V5` epochs | pad-classifier training data / custom-arch checkpoints | Not 11-class masks |
| `Jigu-Review-Copies` | 6 GLB files + note | Unrelated review copies |
| `Jigu_recovery_*.zip` | `eyewear_segmentation_1000_aiqa`: images + **single-class** eyewear-envelope masks, empty `labels/` dirs, `manifest.csv` (`AI_PRELABEL_NOT_HUMAN_VERIFIED`) | Earlier single-class dataset; not usable for 11-class training |
| `jigu_phase2a_reviews*.json`, `jigu_v83_reviews*.json` | review verdict exports for specialist models | Review metadata, not masks |

**Duplicate/competing versions found:** exactly two mask generations per
photo — V1 drafts and V2 proposals. V2 is the newer programmatic pass
(GPT-6.3 Astra batch with contour corrections, per README). No third
annotation version exists.

## Task 2 — Selected annotations

Selection rule applied: **V2 masks are the single candidate set**; V1 is
retained only as `previous_mask_sha256` provenance. No mask was promoted
to "verified" — none earned it.

Canonical schema preserved (verified programmatically):

- IDs 0–11 components + 255 ignore; background 0.
- `invalid_class_ids`: **none** — every mask contains only IDs
  {0,1..11,255}.
- Wearer-relative left/right: index documents the unmirrored-photo
  convention; side-view left/right assignment **cannot be independently
  verified from masks alone** and is flagged where ambiguous
  (`side_lens_visibility` on 11 side views).
- No invisible/absent components fabricated: absent components simply
  have zero pixels (e.g. temples absent in front views, nose pads absent
  in most sunglasses).

## Task 3 — Dataset integrity

All checks executed by `scripts/verify_jigu_v2_dataset.py`
(full output: `reports/jigu_task02/verification_summary.json`):

| Check | Result |
|---|---|
| Index rows / unique IDs | 1000 / 1000 unique `real_*` IDs |
| V2 mask sha256 vs index | 1000/1000 OK (`Jigu-V2/masks/`) |
| V1 previous mask sha256 vs index | 1000/1000 OK (`Jigu-V2/previous/`) |
| V1 drafts == previous | 1000/1000 byte-identical |
| Repo `annotations/jigu-v2/index.csv` | byte-identical to V2 index |
| Repo mask zips | `verify.py`: "Verified 1,000 masks and product split consistency" |
| Image sha256 vs `source_sha256` | 1000/1000 OK |
| Mask dimensions vs index (2400×1200) | 0 mismatches |
| Invalid class IDs | none |
| Empty masks | none |
| Duplicate source images | none (all `source_sha256` unique) |
| Duplicate images across splits | none |
| Product split leakage | none — every product appears in exactly one split |

**Splits (preserved, not modified):**

| Split | Products | Photographs | Expected |
|---|---|---|---|
| train | 175 | 700 | 175 / 700 ✓ |
| val | 37 | 148 | 37 / 148 ✓ |
| test | 38 | 152 | 38 / 152 ✓ |

**Usable counts:** 1,000 image–mask pairs are structurally usable;
**0 are human-verified**. Realistic training-ready count depends on the
Task 02 review completing — see unresolved list below.

## Task 4 — Annotation quality audit

Verification status (all 1,000 rows): `draft_status=UNREVIEWED`.
`source_status` distribution (describes prior-version evidence, NOT
approval of the V2 mask):

- `AUTO_PSEUDOLABEL_NOT_HUMAN_VERIFIED`: 804
- `PILOT_PENDING_HUMAN_REVIEW (AUTO_PROPOSAL_ONLY)`: 189
- `HUMAN_APPROVED_VALIDATED`: 6
- `HUMAN_APPROVED_REJECTED_GATE`: 1

**Human-verified masks: 0. Automatically generated: 1,000. Unresolved:
189 rows flagged for genuine correction** (`reports/jigu_task02/
unresolved_annotations.csv`):

- 95 rows carry reviewer flags: `verify_pads` ×84 (estimated nose pads —
  pads were produced by a dedicated contour pass, ID 11), 
  `side_lens_visibility` ×11 (side views where lens presence is
  ambiguous).
- ~94 additional rows have `unknown_pct > 0` (255 ignore pixels;
  max 1.03% of nonzero pixels).
- 18 components are < 200 px (suspect slivers; examples in
  `coverage_report.json`).

**Per-component presence (of 1,000 images):**

| Component | Images | Note |
|---|---|---|
| left_lens | 989 | absent in 11 flagged side views |
| right_lens | 1000 | |
| left_rim / right_rim | 1000 / 1000 | |
| bridge | 1000 | |
| left_temple / right_temple | 748 / 749 | absent in pure front views (expected) |
| left_hinge / right_hinge | 965 / 718 | right hinge systematically absent in angled views |
| left/right nose pad | 76 / 84 | sparse; sunglasses mostly padless |

**Coverage by category × view** (from `classes` column; full table in
`coverage_report.json`):

- Eyeglasses (200 products, 800 photos): front views lack temples
  (0/200) but show hinges ~198/200 and pads ~61/200; angled views show
  temples but **right_hinge = 0/200** (systematic gap worth review);
  side views lack left_lens in 11 cases; folded views restore
  temples/hinges.
- Sunglasses (50 products, 200 photos): same view pattern; nose pads
  nearly absent (0–13/50 per view) — plausibly real, but pad coverage
  is too thin to train a pad class on sunglasses alone.

**Photographs requiring genuine correction:** the 189 rows in
`unresolved_annotations.csv`, prioritizing the 95 flagged rows and any
row where a view-expected component is absent. Thin metal frames,
transparent rims and folded-tip regions are called out in the package
README as known risk areas; the automated flags are triage only and do
not establish error locations.

## Task 5 — YOLOv8s-seg conversion pilot

Method (`scripts/verify_jigu_v2_dataset.py`): stratified sample of 48
masks (6 per view × category cell, all 8 cells covered), external-contour polygon extraction
per component per instance (`cv2.findContours`, `CHAIN_APPROX_SIMPLE`),
normalized YOLO polygon lines (class index = annotation ID − 1),
rasterized back **per class layer** (YOLO instances are independent
masks; a shared label image would let rim fills overwrite lenses), IoU
per component vs the original mask.

Per-component conversion IoU (`yolo_conversion_pilot.json`):

| Component | Mean IoU | Min IoU | Instances |
|---|---|---|---|
| left_lens | 0.9989 | 0.986 | 48 |
| right_lens | 0.9992 | 0.995 | 48 |
| left_rim | **0.5834** | 0.136 | 48 |
| right_rim | **0.5828** | 0.136 | 48 |
| bridge | 0.9880 | 0.728 | 48 |
| left_hinge | 0.9907 | 0.913 | 44 |
| right_hinge | 0.9945 | 0.930 | 33 |
| left_temple | 0.9937 | 0.915 | 36 |
| right_temple | 0.9957 | 0.961 | 36 |
| left_nose_pad | 0.9509 | 0.888 | 3 |
| right_nose_pad | 0.9304 | 0.870 | 3 |

Topology findings:

- **Annular rim defect (blocking):** rim masks are rings around the lens
  aperture. A single filled polygon cannot encode the hole, so
  rasterization fills the aperture — mean IoU ≈ 0.58, worst 0.136.
  62 hole-fill defect instances observed in the sample.
  Options for review: (a) approximate rings with keypoint-dense outer +
  rely on separate lens class overlap (YOLO allows overlapping
  instances, but training signal for "rim" would include lens
  interior), (b) redefine rim class as the filled aperture region,
  (c) accept degraded rim supervision. **Decision required before
  conversion.**
- **Disjoint components:** 161 multi-component events (temples/hinges
  fragments, pad pairs) — handled correctly as multiple polygon lines
  per class, but very small fragments (<30 px) risk degenerate
  polygons.
- Thin structures (wire rims, temple tips) survive polygonization at
  CHAIN_APPROX_SIMPLE fidelity but thin bridges can drop below
  minimum-point thresholds — bridge min IoU 0.728 reflects one such
  case.

Pilot labels for all 48 samples: `reports/jigu_task02/yolo_pilot_labels/`.
Overlays (original vs mask tint): `reports/jigu_task02/overlays/`.

**Pilot verdict: NOT accepted for full conversion** until the rim
annulus representation is decided. All other components convert cleanly.

## Remaining blockers / honest caveats

1. **Zero human-verified masks.** All 1,000 V2 masks are unreviewed AI
   proposals. The 189 flagged/unresolved rows need genuine correction.
2. **Rim topology** cannot be represented losslessly as one filled
   polygon per instance — needs a schema decision before YOLO export.
3. **Nose-pad coverage is thin** (76/84 images, concentrated in
   eyeglasses front views) — a pad class may be under-trained.
4. **Wearer left/right** follows the documented unmirrored-photo
   convention; mirrored product photos would silently swap sides — no
   automated check exists.
5. V9 "CUDA-Verified" refers to a nose-pad specialist model, not
   verified 11-class annotations — do not confuse the names.
6. Source-image commercial rights remain unverified (per package
   README).

## Files added

- `scripts/verify_jigu_v2_dataset.py` — full verification pipeline
- `reports/jigu_task02/dataset_manifest.csv` — unified manifest
  (1,000 rows, version + verification status columns)
- `reports/jigu_task02/verification_summary.json`
- `reports/jigu_task02/coverage_report.json`
- `reports/jigu_task02/unresolved_annotations.csv` — 189 rows
- `reports/jigu_task02/yolo_conversion_pilot.json`
- `reports/jigu_task02/yolo_pilot_labels/*.txt` — 48 pilot label files
- `reports/jigu_task02/overlays/*.png` — mask overlays
- `reports/jigu_task02/run.log` — script stdout
