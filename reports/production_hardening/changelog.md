# Changelog

All changes belong to the isolated hardening checkout. Six original prepared binaries with overlapping Frame surfaces were retained. The copies under candidates are review outputs. The supplied temple-interface implementation was adapted from origin/fix/temple-geometry-hinge-pivots. The Gold basis implementation and source bundle were recovered from origin/fix/local-pipeline-sync.

| File | Reason | Verification |
|---|---|---|
| `.github/workflows/geometry.yml` | Run the repository tests on Python 3.12 in CI | Workflow written; hosted CI has not run |
| `.gitignore` | Permit the review deliverable GLBs to be tracked | Git file inventory |
| `backend/api/main.py` | Bound generation work and image inputs, propagate calibration or report actual catalog availability | FastAPI video and registry tests |
| `backend/api/processing.py` | Bound generation work and image inputs, propagate calibration or report actual catalog availability | FastAPI video and registry tests |
| `backend/api/video_extraction_routes.py` | Bound generation work and image inputs, propagate calibration or report actual catalog availability | FastAPI video and registry tests |
| `backend/deformer/basis_deformer.py` | Read the recovered Gold topology and supplied basis | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/calibrated_regions.py` | Reuse the authored Gold monotone deformation field | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/constraints.py` | Remeasure correction outcomes and fail invalid fits | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/deformation_context.py` | Own the actual scene meshes and independent request snapshot | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/descriptor_loader.py` | Bind landmarks to canonical world-space named geometry | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/engine.py` | Preserve native identity and transform landmarks with calibrated dimensions | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/lens_deformer.py` | Check the warped lens against independent rim geometry | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/quality_checker.py` | Expose critical constraints and dimension errors separately from the score | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/rim_deformer.py` | Independent width control and ordered front-region warp | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/scene.py` | Resolve world transforms, units, independent instances and computational Frame | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/symmetry.py` | Use a spatial index for nearest-neighbour distances | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/temple_deformer.py` | Preserve pivot and side ownership; vectorize rotations | Geometry unit suite and offline parameter sweeps |
| `backend/deformer/temple_geometry.py` | Infer pivot from temple/frame attachment geometry | Geometry unit suite and offline parameter sweeps |
| `backend/exporter/final_validation.py` | Validate physical serialized geometry, optical interfaces and publication before atomic replacement | GLB units, reload, stale output and failure-path tests |
| `backend/exporter/glb_exporter.py` | Validate physical serialized geometry, optical interfaces and publication before atomic replacement | GLB units, reload, stale output and failure-path tests |
| `backend/materials/pbr.py` | Preserve source textures and attach exportable PBR materials | Review render; commercial appearance remains unverified |
| `backend/measurement/extractor.py` | Use actual lens masks and available physical scale; retain measurement provenance | Known-width mask test and image-path verification |
| `backend/models.py` | Validate positive physical dimensions and carry measurement evidence | Measurement, fusion, and invalid input tests |
| `backend/pipeline/deformation_pipeline.py` | Unify production rejection paths, measurement evidence and final export | Pipeline rejection tests and image smoke run |
| `backend/segmentation/segmenter.py` | Use actual lens masks and available physical scale; retain measurement provenance | Known-width mask test and image-path verification |
| `backend/template_library/compatibility.py` | Bind template identity and lifecycle or rank compatible approved candidates | Registry rejection, hash integrity and Gold tests |
| `backend/template_library/contract.py` | Bind template identity and lifecycle or rank compatible approved candidates | Registry rejection, hash integrity and Gold tests |
| `backend/template_library/loader.py` | Bind template identity and lifecycle or rank compatible approved candidates | Registry rejection, hash integrity and Gold tests |
| `backend/template_matching/template_matcher.py` | Bind template identity and lifecycle or rank compatible approved candidates | Registry rejection, hash integrity and Gold tests |
| `reports/production_hardening/candidates/GT_001_combined.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/GT_001_native.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/browline_orange.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/browline_orange_deformed.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/cat_eye_gold.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/cat_eye_gold_deformed.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/oversized_clear.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/oversized_clear_deformed.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/rectangle_metal.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/round_wire_metal.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/round_wire_metal_deformed.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/slim_rectangle_steel.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/candidates/slim_rectangle_steel_deformed.glb` | Offline candidate or measured-deformation sample | Blender or trimesh reload, Khronos and Chrome |
| `reports/production_hardening/changelog.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/confirmed_bugs.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/contact_inspection.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/deformation_accuracy_report.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/glb_validation_report.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/performance_report.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/previews/after_GT_001_combined_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_combined_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_combined_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_combined_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_combined_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_native_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_native_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_native_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_native_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_GT_001_native_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_deformed_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_deformed_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_deformed_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_deformed_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_deformed_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_browline_orange_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_deformed_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_deformed_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_deformed_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_deformed_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_deformed_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_cat_eye_gold_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_deformed_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_deformed_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_deformed_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_deformed_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_deformed_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_oversized_clear_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_rectangle_metal_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_rectangle_metal_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_rectangle_metal_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_rectangle_metal_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_rectangle_metal_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_deformed_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_deformed_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_deformed_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_deformed_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_deformed_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_round_wire_metal_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_deformed_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_deformed_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_deformed_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_deformed_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_deformed_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/after_slim_rectangle_steel_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_browline_orange_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_browline_orange_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_browline_orange_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_browline_orange_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_browline_orange_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_cat_eye_gold_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_cat_eye_gold_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_cat_eye_gold_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_cat_eye_gold_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_cat_eye_gold_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_geometric_metal_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_geometric_metal_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_geometric_metal_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_geometric_metal_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_geometric_metal_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_oversized_clear_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_oversized_clear_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_oversized_clear_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_oversized_clear_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_oversized_clear_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_metal_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_metal_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_metal_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_metal_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_metal_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_plastic_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_plastic_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_plastic_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_plastic_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_rectangle_plastic_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_round_wire_metal_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_round_wire_metal_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_round_wire_metal_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_round_wire_metal_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_round_wire_metal_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_slim_rectangle_steel_front.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_slim_rectangle_steel_hinge.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_slim_rectangle_steel_quarter.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_slim_rectangle_steel_side.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/before_slim_rectangle_steel_top.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/viewer_1280.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/previews/viewer_390.png` | Rendered GLB or viewer screenshot | Chrome / Three.js preview run |
| `reports/production_hardening/production_readiness_report.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/profile_run.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/raw_template_audit.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/real_product_batch_results.csv` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/reference_image_smoke.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/repository_audit.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/template_inspection_after.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/template_inspection_before.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/template_validation_report.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/test_results.md` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `reports/production_hardening/viewer_checks.json` | Measured evidence, release disposition or reproducibility record | Report inventory and referenced execution |
| `scripts/audit_raw_templates.py` | Reproduce the corresponding inspection, sweep or browser rendering | Executed locally; see named reports |
| `scripts/blender/batch_process.py` | Inspect originals, remove verified overlaps and export independent review copies | Blender batch and reimport |
| `scripts/inspect_contacts.py` | Reproduce the corresponding inspection, sweep or browser rendering | Executed locally; see named reports |
| `scripts/render_previews.cjs` | Reproduce the corresponding inspection, sweep or browser rendering | Executed locally; see named reports |
| `scripts/verify_deformation.py` | Reproduce the corresponding inspection, sweep or browser rendering | Executed locally; see named reports |
| `templates/production/browline_orange/constraints.json` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/descriptor.json` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/landmarks.json` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/metadata.json` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/preview.webp` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/template.glb` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/production/browline_orange/validation.json` | Versioned Browline draft with corresponding geometry, physical metadata, candidate anchors or hash manifest | Bundle integrity, identity, parameter and Blender reload checks |
| `templates/registry.json` | Bind template identity and lifecycle or rank compatible approved candidates | Registry rejection, hash integrity and Gold tests |
| `templates/review/GT_001/README.md` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/deformation/_part_order.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/deformation/basis.npz` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/deformation/basis_metadata.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/geometry/template.glb` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/boundary_correspondence.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/constraints.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/landmarks.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/masks.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/measurements.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/parameter_schema.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/region_masks.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/scale_config.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/template.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/metadata/topology.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `templates/review/GT_001/validation.json` | Recovered Gold bundle or its review status | GT rest geometry, basis, grid and optical self-intersection tests |
| `tests/test_bridge_deformer.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_constraint_solver.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_descriptor_loader.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_gold_geometry.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_lens_deformer.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_measurement_accuracy.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_production_contract.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_rim_deformer.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_template_loading.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_temple_deformer.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/test_temple_geometry.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `tests/video_extraction/test_api.py` | Exercise the named component or assert rejection of a confirmed defect | Executed by pytest |
| `viewer/index.html` | Dispose replaced resources, fit camera clipping and place approved geometry from metre anchors | Local Chrome viewer checks; live webcam remains unverified |
| `reports/production_hardening/segmentation_weights.json` | Local segmentation checkpoint and image-path evidence | CPU YOLO smoke run |
| `.gitattributes` | Preserve binary payloads and LF for digest-bound bundle JSON on Windows and Linux | Staged-byte hash verification |
