# Jigu Hybrid Automatic Eyewear Annotation Engine V2 (2.0.0)

## Run in Colab
Open `Jigu_Hybrid_Annotation_V2.ipynb`, execute in order. CPU is sufficient. It reads the V1 output under `/content/gdrive/MyDrive/eyewear_training_kit/real_eyewear_v1/hybrid_v1_pilot` and uses the existing original photographs. A timestamped V2 folder is written on Drive. No model or image downloads. V1 is never modified. The optional final cell downloads the V2 output ZIP.

## Local run
Python 3.10+; dependencies: numpy, pandas, opencv-python-headless, Pillow, scipy, scikit-image. Run `python hybrid_v2.py PATH_TO_EXTRACTED_V1 PATH_TO_NEW_OUTPUT --original-root PATH_TO_REAL_EYEWEAR_V1`. Omit original-root to render mask-only previews. Destination must not exist. `python test_v2.py` checks the bundled actual run and synthetic scenarios. It expects the included `v2_results/` folder beside the script.

## Results from the uploaded V1 archive
10/10 processed, 0 execution errors; 46 candidate masks, 4 lens pairs, 10 temple masks, 9 projected centerlines, 3 unverified hinge endpoint candidates. 22 rejection records include missing candidates (not 22 removed masks). All 9 regression/synthetic checks passed. Original product photographs were absent from the archive; bundled overlays are mask-only diagrams. The Colab run uses the real images. No independent ground truth, so no accuracy or production claims.

## Geometry and measurement contract
- V1 is the input, not a new inference pass. No automatic new image selection or model training. The view screening is a two-lens/temple evidence heuristic, not pose estimation. Image-left/right is not wearer-left/right. 
- Strict silhouette leakage and border checks on lens masks; independently enclosed frame apertures can replace a seed only when overlap supports it. Rechecking an aperture already used by V1 is not independent validation.
- Rim candidates preserve observed pixels, not guessed thickness or completed rings. Bridge support is restricted to the interlens gap; partial masks possible.
- Front-like temple projections are quarantined. High IoU/containment between temple predictions rejects both. Longest skeleton path measures a visible projected curve; not physical arm length. Endpoint orientation remains unknown unless observed frame proximity supports a candidate, and even then it is unverified. No hinge or nose pad mask certification.
- Original-resolution PNG + RLE and contour hierarchy preserve holes. Draft single-polygon candidates are exported to JSON only if raster round-trip IoU >= 0.98 and no holes/disconnected components. This is format fidelity, not segmentation accuracy. No YOLO `.txt` files or training dataset emitted; partial labels could create false-negative supervision. 11-class export requires independently verified full visible-component coverage and side assignment.
- Optional `--calibration-csv` accepts image, reference_px, reference_mm, confirmed_rectified_coplanar, reference_description. Reference must be measured independently and correspond to the same rectified plane; code relies on the user's confirmation. Only projected lens dimensions and gap estimates are produced. Physical dimensions remain null. No temple length or true 3D dimensions inferred. A header-only template is included.
- All results remain candidate-only. Thresholds are engineering heuristics, not calibrated acceptance criteria. No repo edits, merges or deployments.
