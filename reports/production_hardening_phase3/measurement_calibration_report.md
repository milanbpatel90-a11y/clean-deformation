# Physical measurement calibration

On the reference with a merchant dimension card, the front width of 135 mm was the only input to the image estimate. Aperture proposals produced a working scale of 0.21739 mm/pixel. The fully entered merchant card was tested separately.

| Dimension | Merchant mm | Phase 2 estimate | Phase 3 estimate | Phase 3 error |
|---|---:|---:|---:|---:|
| Lens width | 50 | 59.4 | 51.96 | +1.96 |
| Lens height | 45 | 54.6 | 45.00 | 0.00 |
| Bridge | 18 | 16.2 | 19.35 | +1.35 |
| Temple | 140 | 130.9 | 130.9 assumed | −9.1 |

The original extractor substituted a bridge of 12% of the segmented width, divided the remainder between two lenses, and used 75% of silhouette height for lens height. Those proportions explain the apparent precision of the old lens estimate. The temple fallback was 97% of frame width. Width calibration cannot correct an incorrectly identified measurement boundary.

The new calibration path accepts merchant entries, physically measured entries, size markings, frame width, lens width, or a coplanar marker with known length and an explicit pixel span. A complete physical card takes precedence. The projected aperture method requires two separated, similarly sized, vertically aligned apertures and uses the outer frame for scale only when it extends past both. Tilted photographs with unequal lens widths are excluded from this calculation. No unobserved camera pose or homography is assumed.

Frontal spans from separate photographs are normalized to a shared physical anchor before fusion. Frontal ratios that disagree by more than 6% with the median are excluded. A marker applies only to the photographed plane and view. Profile views can contribute temple information, and top views can contribute rim information. Guesses carry provenance and cannot authorize generation.

The dashboard can inspect a front photograph, display per-dimension sources, accept edits and a size marking, and request explicit verification. Directly supplied values carry an input confidence of 1.0. Image scores are heuristic and are not calibrated probabilities. Only one product had independent dimensions, so this experiment gives no population accuracy estimate.
