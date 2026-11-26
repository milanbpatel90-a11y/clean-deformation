# Confirmed defects and disposition

| Finding on verified main | Change and current evidence |
|---|---|
| Six Frame meshes repeated rendered component triangles | Blender removed only matching faces from separate review copies. All six reimports have zero matches against Frame. |
| Rectangle Plastic contains Cube and inconsistent anatomy | Registry state disabled. It cannot be selected or forced by name. |
| Metadata discovery and defaults could load another template's GLB | Production selection requires the approved registry entry and complete digest-bound bundle. Unknown overrides fail explicitly. |
| Aliases created unrendered geometry copies and multiple nodes could share local vertices | Descriptor and deformation use the same world-space preparation, one mesh per instance. Several aliases for one rendered part fail. |
| Browline's native request displaced vertices and frame-width changes missed their target | Native identity and a shared monotone map across the measured bridge, apertures and lateral rims are tested against independent parameter changes. |
| Temple code took only the first tip, reflected X coordinates and used nonnegative absolute clearance as proof | Side ownership rejects combined tips. Rotations and longitudinal weighting are vectorized. The final gate uses triangle contacts and authored interfaces. |
| Lens validation used its own warped outline; shrinking a lens could mark it valid | Independent rim containment and seat binding validation replace the self-comparison. The geometric-metal regression exposes an actual protruding lens. |
| Requests could be mutated and width validity was unconditional | The context owns its constrained target. It retains a separate request snapshot. Width error above tolerance fails validation. |
| Uniform scaling could succeed after descriptor failure; quality was optional | All active API deformation paths reject failed stages, and publication requires a validated, reloaded GLB. |
| Unscaled geometry and extreme-X VTO anchors | Export converts millimetres to metres, checks round-trip world geometry and derives anchors from descriptor bindings. |
| Missing front inputs could be relabelled as front and the first unreadable filename reopened | Multi-view generation requires a classified front view. Side/top estimates now receive their actual view. Known frame width can propagate from approved video. |
| Whole uploads were read without bounds; CPU generation blocked async handlers | Image reads are capped at 16 MiB per image. A shared two-job limiter admits generation to worker threads. |
| Quadratic symmetry nearest-neighbour distances | SciPy cKDTree replaces the broadcast all-pairs calculation. See the CPU profile and regression suite. |

Open issues include anatomical interpretation of contacts, depth-specific lens seating, cross-sectional temple-length calibration, material fidelity, family-specific tolerances for intentional contact, validated photo confidence, and live webcam accuracy. Several legacy draft deformations fail the diagnostic stage. No commercial asset license was established by this audit.

## Remaining asset findings

- **browline_orange**. Surface analysis identified 115 self-intersecting triangle pairs and 6 intersecting component pairs. Highest self-intersection count: RightNosePad (40).
- **cat_eye_gold**. Surface analysis identified 0 self-intersecting triangle pairs and 13 intersecting component pairs. Altered case: One or more geometric constraints failed.
- **geometric_metal**. Surface analysis identified 4228 self-intersecting triangle pairs and 11 intersecting component pairs. Highest self-intersection count: Frame (1304).
- **oversized_clear**. Surface analysis identified 71 self-intersecting triangle pairs and 11 intersecting component pairs. Highest self-intersection count: LeftTemple (36). Altered case: One or more geometric constraints failed.
- **rectangle_metal**. Surface analysis identified 3548 self-intersecting triangle pairs and 14 intersecting component pairs. Highest self-intersection count: LeftHinge (1051). Altered case: Lens extends beyond the front frame.
- **rectangle_plastic**. Surface analysis identified 0 self-intersecting triangle pairs and 5 intersecting component pairs.
- **round_wire_metal**. Surface analysis identified 62 self-intersecting triangle pairs and 11 intersecting component pairs. Highest self-intersection count: RightTemple (31). Altered case: Constraint failures: 2, Critical constraint failures detected..
- **slim_rectangle_steel**. Surface analysis identified 3438 self-intersecting triangle pairs and 16 intersecting component pairs. Highest self-intersection count: Bridge (1295). Altered case: Constraint failures: 2, One or more geometric constraints failed.
