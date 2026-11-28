# Regression and certification results

| Source tested | Passed | Skipped | Passing subtests |
|---|---:|---:|---:|
| Pristine Phase 2 commit 2e6e97d | 109 | 1 | 4 |
| Working checkout before Phase 3 implementation | 110 | 1 | 4 |
| Working checkout after Phase 3 | 120 | 1 | 4 |
| Isolated staged Phase 3 source, excluding unrelated local changes | 119 | 1 | 4 |

The baseline difference is one pre-existing local test. The pristine baseline ran in 166.51 seconds and the final combined checkout ran in 214.62 seconds using the repository virtual environment, pytest plugin autoload disabled, and `python -m pytest tests -s -q --tb=line`. The historical skip remained. Expected negative-fixture diagnostics appeared in passing runs.

All 14 previously certified requests passed again, including serialized export and Khronos checks. The final sweep validated 1,092 generated models and rejected all eight invalid requests. Seven of eleven separate optical-contour trials passed. All ten retained sample GLBs returned zero Khronos errors.

The automated tests cover physical anchors, markings, inconsistent scale, resolution invariance, perspective screening, observable-view fusion, randomized internal review, original Gold face ordering, physical shaft calibration and synthetic tracking. The pilot exercised the supplied real images separately from synthetic geometry fixtures.
