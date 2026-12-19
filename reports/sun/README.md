# JIGU sunglasses engineering pack

Use the codex/jigu-sun-fit branch with the review dependencies and npm ci. The package contains the three selected source files in sources, rebuilt GLBs and adjacent JSON descriptors in templates, and real-product results in examples. The repo folder is a patch overlay for commit 8bbdcf9. No external binary was added to Git.

## Run locally

From the repository root use the extracted sources folder or a fresh directory. The builder downloads missing sources with pinned hashes and reads the rectangle from templates/raw. Supply a frontal studio image first and three or four distinct supporting photographs of the same sunglasses.

```sh
python -m backend.geometry_fitting.sun ../sources
python -m scripts.sun_preview ../sources front.jpg angle.jpg side.jpg folded.jpg
```

Outputs are in output/internal-review/sun and output/internal-review/sun-products. Use JIGU_BROWSER_SET=sun or sun-products with python -m scripts.beta_browser to check rendering in Chromium. This opt-in CLI leaves the production matcher and upload API unchanged.

## Scope

Two optical outlines come from [Realtime AR for Glasses](https://github.com/lonelycoder1011/Realtime-AR-for-Glasses/tree/02f9053c58978786e66194eead615a47689a9c05/public/models) files 1 and 3. The rectangular outline comes from sun_glasses (1).glb. All three source files returned zero Khronos errors and warnings. The importer takes projected lens outlines only. JIGU rebuilds nine solid parts with no separate pads. X runs across the front, Y points up, temples extend toward negative Z, GLB coordinates and anchors are metres, descriptor dimensions and landmarks are mm. Colors, hardware and temple bends are approximations.

Nominal lens width × height and bridge gap in mm are 50 × 42 and 18 for panto, 49 × 44 and 20 for round, and 54 × 33 and 16 for rectangle. Each passed at nominal size and with paired changes of ±1 mm width and ±0.5 mm height. Tests used a 136 mm frame and 140 mm arms. These are scale assumptions. No calibrated physical accuracy claim is made.

The photo path uses the existing trained model and requires evidence of both temples in supporting views. It estimates endpiece elevation from the outer front silhouette, not a measured hinge pivot. It checks full-rim support using the distance from each lens edge to the light studio background. Profiles are screened by aspect ratio and ranked by bilateral normalized outline error. The actual photographic lens loops drive geometry. These are provisional thresholds on a development sample. A matching profile does not certify style or materials.

All 28 images across the seven original test sunglasses matched the dataset hashes. Existing 11-class inference was cached for the trial. Products with front IDs 977 and 981 matched the round profile and passed serialized geometry and format validation. The other five were rejected. See trial.txt for reasons and normalized RMS values. The previous beta passed zero of these seven. All nine template variants and both product examples rendered with synthetic yaw and nose-anchor placement. Live webcam fit and real-world dimensions remain unverified. No automatic approval or commercial clearance.
