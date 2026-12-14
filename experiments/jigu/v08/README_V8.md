# Jigu Hybrid V8 — development experiment (not production)

V8 selects front and side images from an unordered set of same-product catalog photographs, estimates enclosed transparent lens apertures and two visible side bands from a near-white background, ranks 11 archived prototype templates by lens-contour shape, warps actual template mesh positions, rebuilds single-shell rim and hinge geometry, samples side-profile curvature for high-resolution temple tubes, estimates radial rim thickness from front foreground pixels and gates exported meshes. No SKU-specific coordinates, pretrained YOLO inference, or external model API are used in this run. No proof of product identity or camera calibration. All photographs must be of the same product; use three to five views with open temples. Opaque sunglasses, nonstudio backgrounds, partial rims, and unusual or occluded geometries may be rejected or approximated. Prototype template rights remain unverified; supplied catalog images are for development review only.

## Run a new product (CPU)
From this extracted folder (Python 3.11/3.12):

```
python -m pip install -r requirements.txt
python code/v8.py path/front.jpg path/side.jpg path/oblique.jpg path/rear.jpg --templates templates --output new_product
```

Use a new empty output directory each time. Input filenames/order are not used for classification. The engine takes the first safe template among the three highest-ranked candidates, or returns a rejection. It exports a diagnostic GLB and sidecar only on the mesh screen gate. The screen excludes adjacent/coordinate-sharing faces, allows specific intended attachments, and does not check containment or penetration depth. Inferred physical dimensions are template-derived guesses. Do not use for prescription fit, real scale, or merchant release. Bridge contact anchor is estimated. Side views yield two projected paths with unknown anatomical identity, so V8 applies a shared profile to both temples; front/rear depth, lateral splay and tip beyond observed support are priors. Bridge/endpieces and hardware remain simplified. Metal nosepads are omitted even if available on source templates. Frame color is a median foreground estimate, not calibrated texture recovery. Oblique and rear do not drive the deformation; optional lens-only post-fit weak-perspective check in `oblique8.py` is not calibrated reconstruction.

## Repeat the exact reserved-product development benchmark
The 108 verified images and `verified.csv` are from the older 27-product V7 reserve; original bytes hash-match all entries. These photos were inspected and used during V8 development. View indices in the manifest are used only by the evaluator, not the reconstruction algorithm. Run in a clean folder:

```
python code/benchmark8.py .
python code/audit8.py . report
python code/refine8.py .
python code/audit8.py . refined
python code/oblique8.py .
python -m pytest -q code/test_v8.py
```

The first run uses template-derived uniform rim wall thickness. The refined run uses automatic pixel ray thickness on the successful products; V8 CLI uses refinement by default. The scripts resume previously completed per-product reports, so remove outputs or use a new clean folder when changing code. The local experiment found 24/27 diagnostic exports, two sunglasses rejected for insufficient lens apertures, one optical product rejected for insufficient side evidence. All 24 refined models passed the implemented mesh screen and reopened. Front silhouette proxy is a similarity-aligned comparison of rendered frame footprint and foreground pixels outside fitted lens apertures, not manual ground truth. It includes effects of shadows/occlusion and is not full-object IoU. Lens IoU is a fitting-data score against recovered convex apertures. None of these are independent accuracy benchmarks. The optional oblique check found 7 converged low-residual cases (all correct catalog oblique views); no geometry updates. 17 unresolved; no verified cameras. No official Khronos validation locally. Actual V8 webcam rendering and product fit are unverified.

## Use existing face tracker without changing its code
The bundled `tracking_v792.zip` is the original V7.9.2.1 hotfix ZIP. To check all produced fitting contracts with Node.js, extract it to `tracking_v792/`, then:

```
node code/check_vto.mjs . tracking_v792
```

To create a test app for a particular diagnostic model (output folder must not exist):

```
python code/make_vto_demo.py tracking_v792.zip refined/561_pm1365/diagnostic.glb refined/561_pm1365/diagnostic.fit.json new_vto_demo
```

Only the two GLB/model metadata assets and Windows startup port are changed. All tracking source files remain byte-identical. No backend or repository files are modified. Select 480p inference manually. Old UI wording may still refer to the V7.8 asset. The original Zenni asset remains in the original archive. The demo does not certify the new product's physical fit, runtime speed or occlusion.
