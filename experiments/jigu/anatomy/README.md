# Anatomical segmentation experiments

Historical source and metrics from the CPU baseline (model), V4 through V9 and the V9 CUDA review. These folders describe the segmentation experiments separately from the existing geometry archive. Scripts may refer to private files, original archive layouts and adjacent research directories. Checkpoints, catalog photos, crops, private notebooks containing image payloads and prediction masks are excluded. Run historical experiments only in a separate working copy.

The release folder contains validation threshold selection, blind mask scoring and physical measurement comparison utilities. Run hinge.py then eval_hinges.py from this directory with the private V4 checkpoint, cached images, index and prediction archive restored. These tools use temporary files under /tmp. See the [review summary](../../../reports/hinge_review/README.md) for results and remaining limitations.
