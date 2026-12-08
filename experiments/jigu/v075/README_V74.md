# Jigu V7.4 — experimental mesh-constrained fitting

The real archived browline_acetate GLB is NOT repository browline_orange. The latter was inspected remotely, not fitted locally. All source products remain blocked. No production output or physical dimensions are claimed.

Run: `python run74.py INPUT INPUT/browline_acetate.glb OUTPUT` after installing numpy scipy opencv-python-headless trimesh pytest. `V74_ROOT=INPUT python -m pytest -q test_mesh74.py` runs checks on the archived asset. CPU only.

The 3 eligible groups come from V7.3; 15 are not eligible. Fit uses real mesh vertex transformations, projected convex hulls for lens outlines and depth-section mean paths for temple evidence, not full rendered silhouette/visibility, and has no merchant scale or true camera calibration. Template family is unverified. No automatic wearer-side assignment. A fixed artificial asymmetric deformation produces a diagnostic GLB, not a reconstruction of any product. Mesh face counts, bounds and area ratios are checked; self-intersections, lens/rim fit, hinge clearance and official Khronos validation are not certified. Active duplicate Frame alias suppressed only for exact transparent aggregate. All inputs are treated as experimental and rights not verified.

The notebook replays the exact archived asset and input files. It also includes an optional separately uploaded repository Browline Orange inspection cell; that cell does not promote or export that asset.
