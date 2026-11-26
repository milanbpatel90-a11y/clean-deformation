# Regression results

| Run | Passed | Skipped | Passed subtests | Time |
|---|---:|---:|---:|---:|
| Baseline at 366cc0a, before edits | 98 | 1 | 4 | 111.71 s |
| Phase 2, including real local pilot photo | 109 | 1 | 4 | 114.04 s |

Both runs used the repository virtual environment with `python -m pytest tests -s -q --tb=line` and pytest plugin autoload disabled. The historical skip was retained. The negative fixture that intentionally omits Gold delivery files prints validation errors during a passing test.

The eleven added cases cover physical lengths 135/140/145/150 mm, rigid root and tip zones, three-dimensional lens seating, measured component contact, intersecting shells, exact separation of nearly coincident triangles, commercial eligibility, schema rejection, source-resolution masks on a real photo, and a combined production-export check with an unsupported configuration. The real-photo test skips on installations without the local pilot image. The deterministic certification sweep and Khronos checks add 14 serialized geometry cases outside pytest.
