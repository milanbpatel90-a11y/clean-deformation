# Studio recovery on the JIGU development cohort

The unified owner preview produced 32 GLBs from 38 products (84.2%). It kept all 15 earlier successes and recovered 17 of 23 rejections. Each product has four photographs. We used this cohort to develop the method, so the result cannot establish performance on unseen stock.

## Local use

With review dependencies and Node modules installed, run the development server on loopback. In PowerShell use

```powershell
$env:JIGU_LOCAL_VIEWER = "1"
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8765
```

Sign in at http://127.0.0.1:8765/login?owner=1 with an existing owner account. Open /viewer/, select four or five distinct Multi-View photos on a light background, including a straight front and both sides, and use **Preview from 4–5 photos**. The viewer displays a temporary review model. Production generation requires independently confirmed measurements and a compatible approved asset. Neither the production matcher nor commercial approval changed.

## Evidence and limits

The [per-product report](trials.json) uses the same order as [the input groups](../beta/trials.json). The prior flag means the product succeeded in [the earlier unified run](../unified/trials.json). We verified all 152 photo hashes against the manifest, ran jigu_anatomy_11_best.pt once per photo and replayed its masks and detections in reverse photo order. No annotation masks or retraining were used.

The original routes supplied seven imported fits, six standard beta fits and two sunglass fits. The 17 new fits use studio contours in the beta route. Only specific pre-assembly evidence or range failures qualify. The studio path checks bilateral lenses, rim coverage, bridge spans, endpiece alignment and temple evidence from other views. For thin frames it can estimate paired pads from nasal projections. One or two observed spans guide the bridge geometry. An assembly or export failure ends the request.

Studio ranges in beta_registry.json are experimental bounds based on scaled projections in this cohort. They are not physical measurements. Frame width and temple length are assumed at 136 and 140 mm. Pad shape, hinge location, bridge height, material, tint and temple shape are approximate. Inspect the result against the original product.

| Rejected product | Reason to inspect before retrying |
| --- | --- |
| 372/luspl00922 | Ambiguous bridge spans |
| 1232/mt7615 | Disconnected lens segmentation |
| 1337/pm1457 | Incomplete rim coverage |
| 173/hmt0073 | Asymmetric pad observations |
| 116/spm0359 | Full rim could not be verified |
| 289/lusmt00474 | Unresolved nasal projection |

All 32 outputs passed the existing export checks and Khronos validation. Their SHA-256 values matched the files on disk. Three.js in headless Chromium loaded all 32, checked anchors and rendered three simulated poses each. A separate viewer test with mocked HTTP responses exercised the 135 mm sizing conflict, production rejection guidance and explicit preview button. Physical accuracy, live webcam fit and commercial readiness remain unverified.

## Reproduction

Run `python -m scripts.benchmark_recovery /path/to/images` to repeat inference and export into a fresh internal directory. The command checks photo hashes, product membership, earlier successes and the 80% threshold. For the browser test use `CHROMIUM=/path/to/chromium JIGU_BROWSER_SET=unified python scripts/beta_browser.py` with only the candidate GLBs in output/internal-review/unified. Photos, model outputs and inference caches stay outside the commit.

The regression run passed 260 tests and four subtests with two warnings. A FastAPI TestClient run with the owner identity overridden used real inference on groups 6 and 35 (HTTP 200, GLB) and group 36 (HTTP 422, unresolved nasal projection). Group numbers are zero-based. This check did not exercise actual credentials.
