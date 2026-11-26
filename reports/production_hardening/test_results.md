# Test results

## Baseline and environment

Verified main, before changes: `python -m pytest tests -q --continue-on-collection-errors --tb=line` returned 60 passed, 1 skipped, and 2 collection errors. This Python installation lacked ImageHash and the httpx2 package required by its Starlette TestClient. Both were installed in an isolated virtual environment. Open3D, Ultralytics and the browser/validator tooling were also installed locally for verification.

The detached reference checkout at 2212404 ran `tests/test_gold_template.py` and `tests/test_gold_calibration.py`: 12 passed in 86.02 s after installing the dependencies. These tests verify actual GLB vertex and triangle ordering, native rest geometry, a 108-combination feasibility grid, an independent dimension Jacobian, range rejection, branch-specific API round trips and self-intersections in five parts at three parameter settings. The reference checkout uses its own API. Its successful generation does not certify the hardening branch for release.

## Hardening branch

The full `tests` directory ran under Python 3.12 with the repository's installed geometry, vision and video dependencies. The ordinary capture-mode run previously reported all assertions completed but exited with Windows status 0xC0000008 during teardown. The final capture-disabled run (`python -m pytest tests -s -q --tb=line`, plugin autoload disabled) exited 0: **98 passed, 0 failed, 1 skipped, plus 4 passing subtests in 92.12 seconds**. The pre-existing skipped test refers to the historical metadata-only Gold adapter. The new Gold geometry tests exercise the recovered bundle.

The CPU image smoke run used three synthetic repository photos. The default six-class YOLO checkpoint detected zero objects, all three image calls rejected the input, and no GLB was created. A labeled-mask test verified the known-width physical conversion separately. The image smoke run has no real-product accuracy denominator.

The browser renderer and Khronos validator ran against the local candidate files. See viewer_checks.json, glb_validation_report.json and previews/. There were no live external deployments, camera tests or merchant uploads.
