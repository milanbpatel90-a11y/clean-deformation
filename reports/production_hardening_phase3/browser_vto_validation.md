# Browser and tracking acceptance

Chrome loaded a generated Browline review GLB at 1280 × 800 and 390 × 844. Both viewport tests exercised the review asset's try-on eligibility check. The review assets remain unavailable for merchant or webcam try-on. The viewport images and browser version are under previews and viewer_checks.json.

A separate deterministic test feeds the actual viewer pose handler synthetic coordinates for front, left and right yaw, up and down pitch, and changing scale. It verifies rotational agreement and the transformed bridge point against the supplied nose position. It checks that an absent face or incomplete landmark set hides the model. The synthetic fixture exercises the arithmetic without enabling the actual review asset. It does not establish camera projection accuracy, motion-to-photon latency, physical fit or occlusion on a person.

### Owner webcam acceptance checklist

- Use a consenting participant and a model authorized for the session. Record browser, device, viewport, camera resolution and actual frame dimensions.
- From the front, compare nose bridge and optical centers with facial landmarks and a known physical reference. Repeat at near and far distances.
- Turn left and right, then look up and down. Inspect hinge position, temple direction and temple occlusion behind the head. Inspect lens transparency over both eyes.
- Hold still, move quickly, leave the frame and return. Record jitter, lost frames, recovery time, median and worst frame time. Confirm the model disappears when tracking is lost.
- Repeat on a physical mobile device, test rotation, then stop capture and verify camera release. Record observed errors and explicit owner acceptance.

No authorized live session or consented prerecorded face sequence was available. Actual scale, real-face alignment, temporal stability, transparency under camera lighting and mobile device performance remain open.
