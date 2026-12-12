# Jigu V7.9.1 — adaptive tracking stabilization lab

Separate, static update of the exact V7.9 integration package. Same GLB and fit metadata, pinned MediaPipe FaceMesh and Three.js dependencies, original camera/render lifecycle. No changes to either GitHub repository. No backend, account or upload endpoint. Diagnostic only.

## Run on Windows
1. Stop the old server (Ctrl+C in its CMD window). Extract this new ZIP to a separate folder, e.g. Desktop/Jigu_V791. Open that folder, enter `cmd` in Explorer's address bar.
2. Run `py -3.12 -m http.server 8000 --bind 127.0.0.1` (or `python -m http.server 8000 --bind 127.0.0.1`). Keep the window open.
3. Open http://localhost:8000/ in Chrome/Edge. If the title still says V7.9, verify the server folder and hard refresh (Ctrl+F5). Internet and WebGL2 are needed for pinned CDN dependencies. Click Start camera and grant permission.
4. Enter measured binocular PD if known; otherwise the illustrative 64 mm setting is not an independent physical calibration. Keep PD, stand-off, mirror and depth-mask settings identical between modes.

## Actual device A/B test
- Select V7.9 original baseline. Wait two seconds after tracking begins, look straight ahead at a fixed point, keep your head and camera still, click Start stationary test, wait 10 seconds, click Finish stationary test, then Export test JSON. Save this before recording again.
- Select V7.9.1 adaptive, wait two seconds after reacquisition, repeat at the same distance and lighting. Export the second JSON. For a more reliable comparison repeat each mode three times, alternating order.
- In adaptive mode perform separate slow left/right, up/down, roll, near/far, fast movement, face leaves/returns, and camera stop/restart tests. Toggle facial depth mask; ensure clipping does not increase during motion. Verify original texture. A screen recording is optional; only share it if comfortable.
- Report both JSONs and any visible lag, shaking or clipping. RMS is 3D pixel-space pose variation around the mean, includes actual movement, not screen-space registration error. Accepted pose rate is not display FPS. `send_duration` measures awaited SDK call duration, not end-to-end latency. Sample counts and rejected callbacks are also reported; a low RMS with poor coverage is not a pass. No raw landmarks, facial images or per-frame pose samples are exported. Samples are held in memory only until finish (maximum 1800 samples or 60 seconds from first sample); there is no upload.

## Changes
- Independent adaptive position, quaternion shortest-arc SLERP, and log-scale low-pass filtering; velocity is smoothed before taking magnitude, with separate minimum cutoffs and motion gains. This is One Euro-inspired, not an exact reference implementation. Scale itself remains derived from iris PD, eye-corner span is only a motion cue. Bridge target blends the current landmark with an eye-relative prior established at acquisition; its physical contact point is not certified.
- Transient outlier suppression, two coherent observations to acquire, hard jump reacquisition, immediate concealment on missing/invalid landmarks; timeout hides stale output after 350 ms. The baseline mode retains original V7.9 landmark filtering path for comparison. Mask is transformed from current raw pose to stabilized pose, which may introduce lag relative to the video during rapid motion. It is not full head/ear/hair occlusion.
- Same GLB bytes and fit JSON; no product geometry, texture or size-policy changes. No API credentials. Existing security blockers in repository 21 remain unresolved; do not integrate its backend until repaired.

## Automated validation
Run `node --test tests/*.test.mjs`, `node --check app.mjs`, `node tests/benchmark.mjs` (Node 22). See `test_results.txt` and `synthetic_benchmark.json`. Original V7.9 tests are retained. Benchmark uses an artificial face with Gaussian noise; same streams for each filter. Parameters tuned on seed 79; additional seeds are sensitivity checks, not real-world independent data. No webcam or actual MediaPipe inference can be run here. Synthetic rates are input sampling rates, not measured device performance. No end-to-end latency or production accuracy certification.

See README_V79.md for original integration architecture and asset contract. Its historic test results are not current V7.9.1 live results.
