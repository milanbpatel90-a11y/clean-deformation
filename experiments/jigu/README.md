# Jigu experimental development archive (V1–V8.3.1)

This is a source-only collection of historical experimental packages, not a replacement for the production API or a claim of commercial readiness. Version directories preserve original relative source paths. V1 is represented by its notebook. The latest geometry source is in `v083/code`; latest annotation source is in `v0831`, with the already-patched review UI under `v0831/ready_ui`. The validated tracker source is in `v07921`.

Original inputs, templates, checkpoints, catalog photographs, generated GLBs, mask files and per-person webcam logs are deliberately excluded from this public-repository import. Obtain these privately from their original packages only after confirming usage rights. Original notebooks expect their original input ZIP layouts; they will not run on this source-only archive alone. Some tests depend on those private inputs.

V8.3.1: 196 preliminary masks, 123 images with anatomical proposals, 11 data-integrity tests previously passed; no approved annotations, fresh SAM3/GlassesDetector inference or custom full-component YOLO training yet. V8.2: 41/43 diagnostic exports, one guided; independent physical accuracy not verified. V8.3: structural gate and reviewed-data training workflow prepared; construction ranking did not improve coarse review agreement. V7.9.2.1: preserve existing tracker; desktop stationary metrics passed several device tests, but dynamic latency, mobile performance and actual fit remain unverified.

See `SOURCE_MANIFEST.json` for file provenance and checksums. Nothing here changes backend routes, deployment configuration or the main production pipeline.
