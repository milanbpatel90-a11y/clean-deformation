# JIGU internal photo preview trial

**13 of 38 products generated a validated GLB (34.2%).** The 13 were all eyeglasses (13/31). No sunglasses passed (0/7). This measures generation coverage. Physical accuracy, photographic similarity, optical performance, mobile tracking and commercial rights remain unverified.

## Run a preview

Use the repository's Python review dependencies, Node dependencies and the pinned 11-class model on main at 6448368. Start the existing FastAPI application on loopback in development with JIGU_LOCAL_VIEWER=1. Sign in as owner. Use the existing authenticated session and CSRF token on that same local origin. The endpoint is POST /api/review/beta.glb with four or five multipart fields named images. It returns a temporary GLB with no-store caching or responds with a reason for rejection. It never registers a merchant asset. The existing production routes and viewer approval checks are unchanged.

For a local Python run from the repository root, place four or five photos of one product in a fresh photos directory. Include a straight front and angles showing both temples.

```python
from pathlib import Path
from backend.pipeline.beta import BetaPipeline

result = BetaPipeline().run(
    sorted(Path("photos").glob("*.jpg")),
    Path("output/internal-review/example.glb"),
)
print(result["evidence"])
```

## What the beta registry permits

Both profiles in [beta_registry.json](../../backend/geometry_fitting/beta_registry.json) are for local engineering review only. A pass requires geometry checks on each serialized output. No source GLB was granted new approval. The two profiles share the existing procedural groove builder, using the observed aperture loops instead of substituting a prebuilt frame. The original wire and Browline ranges are unchanged.

The selector scores frontal symmetry and temple visibility, requires both temples in additional views, cross-checks the bridge against the inner lens gap and checks that hinges flank both apertures. It averages small bilateral differences and rejects inconsistent pairs instead of clipping values to fit. The front drives aperture shape, rim thickness, hinge elevation, tint and frame color. The thick full-rim profile uses nine parts. The padded profile adds two lofted pads using their observed height, spacing and vertical offset. The rear mounting gap is checked before export. Only one padded example passed. Neither profile infers actual materials, logos, wrap, bridge style, temple length or ear curve from multiple views. Plastic and metal are rendering proxies. Separate pad evidence can be missed.

The model uses wearer labels. Image left is wearer right. The geometry builder mirrors the front into its established Left = negative X convention, with Y up and temples toward negative Z. Geometry and landmarks start in mm. Exported coordinates and anchors use metres. The reference frame width is 136 mm and arm length is 140 mm. Both are assumptions. No claim of calibrated sizing follows from the measurements.

We measured 175 training front masks from Jigu V2 after verifying hashes. These are proposals. The 2nd and 98th percentiles on a nominal 136 mm front were 45.86–60.09 mm lens width, 31.73–51.12 mm lens height and 10.74–22.74 mm gap. The beta registry rounds these to whole mm and additionally requires endpiece clearance. Rim and pad limits are engineering choices. These ranges are not a physical product dataset or a certification of all combinations.

## Trial evidence

[trials.json](trials.json) records each product, source IDs, outcomes and hashes. The 152 test JPEGs matched the repository manifest. CPU inference used the existing SHA-checked JIGU 11-class checkpoint at 1280 pixels. No training or test masks entered prediction. For iteration, instance detections and masks were cached locally and replayed through selection and export. Repeating that stage reproduced the report byte for byte. This was a development evaluation with visible test results. Use a fresh independent set for a launch estimate.

| Outcome | Products |
|---|---:|
| Thick full rim passed | 12 |
| Padded full rim passed | 1 |
| Insufficient rim, hinge or bridge evidence | 13 |
| Uncertain bilateral pads | 6 |
| Outside lens width or bridge width range | 4 |
| Outside rim thickness range | 1 |
| High or double bridge | 1 |

All 13 unique GLBs passed Khronos format validation and the existing serialized geometry checks including lens seats, collisions, temple lengths and hardware bindings. Maximum hinge drift was 0.401 mm rounded up, bridge attachment gap 0.021 mm rounded up, absolute temple length error 0.0015 mm and lens depth gap 0.04 mm. These compare the mesh with its own targets. Chromium rendered every output in Three.js at yaw 0 and ±0.45 radians using synthetic nose and hinge placement. This isolated smoke test does not use a camera or exercise live tracking. The production viewer still rejects review assets. FastAPI TestClient returned 401 without a user and 403 with an editor override. With an owner override it returned a binary GLB for product 1316/pm0917.

## Source library

[catalog.csv](catalog.csv) covers 64 files including 54 raw files. Four byte-identical pairs leave 60 distinct hashes. Similar designs with different encodings may remain. Raw family labels are provisional three-axis silhouette assessments. Rim candidates and material hints need confirmation. The catalog leaves 45 materials unknown. Mesh format alone cannot establish wearable geometry.

[Repair trials](repair_trials.json) removed 59,935 duplicate frame triangles across five diagnostic copies and corrected the Nerd animation stride errors. [Loose Browline](loose_repair.json) lost two degenerate faces. The loose diagnostic frames were converted from mm to metres. Raw units, missing parts and hardware bindings remain unresolved on other models. Never substitute these copies into production.

| Family | Preferred existing candidate for further work | Reason or blocker |
|---|---|---|
| Browline | production/browline_orange | Existing discrete geometry evidence covers 14 settings only |
| Rectangle | GT_001 | Explicit deformation basis, unresolved seating and dimension definitions |
| Thin rectangle | slim_rectangle_steel | Named components, bridge calibration required |
| Round | round_wire_metal | Named rims, incomplete seat evidence |
| Cat eye | cat_eye_gold | Duplicate repair succeeded, seat evidence incomplete |
| Oversized | oversized_clear | Named parts, depth coverage incomplete |
| Geometric | geometric_metal | Dimensions need reconciliation |
| Aviator, sport, rimless and other raw styles | None selected | No verified compatible assembly |

The raw metadata declares 50 [CC BY](https://creativecommons.org/licenses/by/4.0/), one [BY-SA](https://creativecommons.org/licenses/by-sa/4.0/), one [BY-ND](https://creativecommons.org/licenses/by-nd/4.0/) and two [BY-NC-ND](https://creativecommons.org/licenses/by-nc-nd/4.0/) files. Three ND files are excluded from distribution of adaptations. Attribution, source authority, share-alike obligations, trademarks and rights for the ten other GLBs remain to be verified where applicable. No raw mesh, generated GLB or photograph is included in this change.

## Reproduce

Use a clean internal-review output folder. Supply the extracted V2 root with images and masks directories. Browser testing needs Python Playwright and Chromium. Set CHROMIUM to a local executable if needed.

```sh
python -m pip install -r requirements-review.txt playwright
npm ci
python -m scripts.beta_inventory
python -m scripts.beta_trial /path/to/extracted/Jigu-V2
python -m scripts.beta_browser
python -m pytest -q
```

Final regression run on Linux with Python 3.12, CPU PyTorch, Open3D CPU, python-fcl 0.7.0.11 and Ultralytics 8.4.249 passed 241 tests and four subtests in 129 seconds. Two warnings concerned a pytest deprecation and the legacy bridge clamp. An earlier run without python-fcl had 23 failures. Installing the existing review dependency resolved them. The new selector rejects out-of-range values.
