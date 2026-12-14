# Jigu template review · 12 December 2026

**Commercial release is on hold for every model.** The only scoped geometry pass is the version 1.0 Browline Orange bundle under `templates/production`. This is an internal engineering assessment. It covers only the 14 exact combinations from its descriptor. It does not cover the older loose Browline file, arbitrary combinations within the limits, custom contours or real-world fit.

## Decisions

| Asset | Result | What remains |
|---|---|---|
| Browline Orange v1.0 | All 14 specified configurations passed. All 12 values just beyond individual bounds were rejected. | Verify rights, independently measure real products, and validate physical fit with live mobile tracking. Enforce the discrete scope before release. |
| GT_001 | Basis integrity and native deformation passed. The native arm arc was about 156.99 mm and review correction brought it to 155.07 mm. | Resolve conflicting frame and bridge definitions between the measurement file and basis. Verify lens seating and hardware interfaces before a release export. |
| Cat Eye Gold, Oversized Clear, Rectangle Metal, Round Wire Metal | Duplicate triangles prevented native export. | Diagnostic copies remove repeated faces. Reconstruct and measure the actual rim grooves, bind both hinges, and author safe ranges. |
| Slim Rectangle Steel | Measured bridge width was 26.384 mm, outside tolerance. | Establish bridge endpoints from measurements and rebuild the rim apertures. |
| Geometric Metal | Native width, bridge and both lens sizes missed their targets. | Reconcile the geometry scale and dimensional definitions with the source model. |
| Rectangle Plastic | Disabled. Descriptor expects LeftTemple, which the file lacks. | Map the real parts, remove placeholder geometry and calibrate the frame before testing again. |
| Acetate Black, Browline Metal, Clubmaster Brown, Plastic Tortoise, Rimless Titanium | Metadata points to Geometric Metal. | Supply each matching mesh or retire the alias. |

## Files and scope

The 64 source GLBs contain 60 distinct byte sequences. The 54 raw files include four duplicate pairs. Inventory checks cover file hashes, Khronos validation, mesh counts, finite vertices and zero-area faces. They do not certify raw models for deformation. The loose Browline has two zero-area faces. Use the calibrated bundle instead.

One original file, nerd_glasses.glb, has four animation stride errors. Its review copy preserves the binary animation data and removes redundant stride declarations. Five further diagnostic copies remove coincident Frame triangles. These five use the legacy millimetre convention and are converted to metres for inspection. None has confirmed bilateral lens seating. Rectangle Metal now needs a computational Frame binding. Do not substitute any diagnostic copy into production.

- [Inventory CSV](inventory.csv) lists every source GLB and identical copies.
- [Browline assessment](browline_geometry.json) binds geometry results to file hashes.
- [Engineering trials](engineering.json) contains measured dimensions, per-side contact metrics, rejection reasons and native failures.
- [Basis review](gold_review.json) and [repair trials](repair_trials.json) record separate review-only checks.

## Reproduce

From the repository root with Python 3.12, Node.js and Open3D runtime libraries installed, run the following commands. The audit overwrites these generated evidence files and writes diagnostic GLBs only under output/internal-review/geometry-candidates.

```sh
python -m pip install -r requirements.txt pytest
npm ci --ignore-scripts
python -m scripts.audit_templates
python -m pytest -q tests/test_template_certification.py
```

The script records individual failures in the reports. A successful script exit alone is not a certification. Check the verdict, intended scope and per-case evidence. No production flags are changed.
