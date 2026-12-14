# Jigu V8.3.1 — review-only automatic component proposals

## Start here (Windows)
Extract the ready-to-review ZIP, open `review83`, double-click `START_REVIEW.bat` and open http://localhost:8004/. Stop any old server if needed. The original image IDs, bytes, split and V8.3 approval JSON schema are preserved. Existing saved V8.3 reviews can be imported; imported edited masks take precedence over the new proposal. No prior approved edits are overwritten. Export reviews regularly.

- Use Next unreviewed and Next high-priority; all images begin pending.
- Show original toggles the overlay. Select a component class and use Region assignment to click a neutral single-component candidate; confirm its identity. Only currently unknown pixels change. Mixed generic foreground regions cannot be assigned by one click; use brush/polygon.
- The yellow highlights are unresolved candidates, not labels. Side views have no automatically assigned anatomical components; folded temples stay unknown. A neutral region can be split or edited manually.
- Review all visible components and empty background. The proposal can mislabel shadows, rim/temple boundaries, lens apertures, partially obscured lenses and transparent overlapping components. Check catalog view and wearer-side identity. Use 255 for genuinely unresolved pixels. No invisible hardware labels.
- Explicit approval is required per image; a mask with no component pixels cannot be approved. Validation/test images with >15% unknown are excluded by existing training gate. Never treat proposal coverage as accuracy.

## Local result
196 input image and hint hashes verified against original review manifest; 196 draft masks and neutral-region maps. 123 images contain anatomical component proposals (previously 48). 73 still require anatomical assignment, including all 49 side views. No nose-pad proposals were generated locally. Hinge proposals reused only where supported. Geometry uses catalog view indices as supplied priors and does not establish true anatomical identity. Cached V6.3 binary temple hints reused; no fresh neural inference in this run. SAM 3/GlassesDetector weights were unavailable locally and old teacher archives did not match these image IDs. No reviewed masks, no training, no GLB or tracker changes.

## Optional GPU refinement (recommended before bulk review)
Use Jigu_V831_SAM3_GlassesDetector.ipynb and Jigu_V831_GPU_Inputs.zip in Google Colab, T4 GPU. Obtain permitted access to facebook/sam3 in Hugging Face first and optionally add HF_TOKEN as a Colab secret (never paste in shared code). If you already have compatible Hugging Face weights, set MODEL_ID to their path. Model and dataset rights must be verified for commercial use. Notebook calls fresh SAM3 text prompts and GlassesDetector binary segmenters on the actual review images. It saves per-image evidence and errors, supports caching, fuses results with geometry and V6.3 hints, and exports a new review ZIP. GPU code is syntax-checked and fusion interface tested; the external model calls have not run in this environment. Prompt success/accuracy is not guaranteed. Some transparent thin components may still need manual review. If model init fails, fix it rather than assuming inference succeeded.

The 11-class schema is unchanged: background 0, component IDs 1–11, ignored 255. Review exports remain compatible with original V8.3 training gate; use the new review kit as dataset input when training. All QA metrics are proxies, not human accuracy. No automatic approval.
