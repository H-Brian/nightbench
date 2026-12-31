# When camera evidence stops supporting a placement claim
2026-12-21 · CPU-rendered staged MuJoCo images · no learned policy, arm actuation, live robot, or dynamic physics paths

## Decision
**Keep the evidence-validity contract as a narrow component; do not build a generic deterministic success oracle.** In sprint 07's real SoTac cup rollout the bowl moved and a camera-based location/shape check wrongly confirmed placement. Here we tested known target/workspace references and capture timing in a separate staged puck-placement task. A correctly applied 2-D predicate can still be false evidence of completed work: references can move together, timestamps can be misleading, and height/support may be missing. This is not a safety control or deployment recommendation.

## Fresh experiment
MuJoCo 3.3.0 rendered 640x480 RGB images of a 3-D tabletop (OpenCV 4.11.0, software GL llvmpipe CPU verified). Original fiducial grids generated using OpenCV ArUco dictionary and MuJoCo geometry primitives. No third-party robot assets or data downloaded. Bodies and camera poses directly set in the model, then mj_forward and actual renderer used. **No stepping of robot dynamics**, robot policy, or hardware. Staged truth from simulated world positions, not image/checker.

Two fresh positional seed ranges 20–29 and 50–59, same frozen algorithms and grid: 17 scenarios x 10 seeds x paired inside/outside = 340 each, **680 staged cases** altogether. They are not independent physical trials or population prevalence. Both runs produced fresh renders. Old images/metadata injected hypothetically, not an actual camera failure or attack. Every method receives identical pixels and packet within a case.

Three distinct task scopes:
- Relative planar: puck center within 35 mm of current target center in world x/y; target permitted to move.
- Fixed planar: same, plus actual target center within 8 mm of original workspace position.
- Resting-height proxy: fixed planar plus staged z height matches nominal. Only a geometric proxy, not actual support/contact/stability because dynamics not run. A planar verdict must not claim this.

Methods:
1. Frozen initial image-to-target plane mapping (static location baseline).
2. Target tag homography tracks target-relative location, known marker offset.
3. Target tag + two world tags, require world mapping fit max pixel error <=2 and target displacement <=8 mm. Assumes tags remain attached and fixed as appropriate. Four-corner target homography self-fit is not independent validation; even two world tags can move coherently.
4. Add metadata age <=200 ms, nonnegative age, and capture sequence >= expected minimum. Invalid timing -> unknown. Assumes trustworthy timestamps, sequence, clocks; not anti-replay security.
5. Guarded relative contract (no world tags required if goal explicitly moves with target).

All methods use same red-component segmentation, requiring unique plausible visible object. No inferred identity from color. Fixed verdict negative if measured displacement exceeds tolerance, unknown when references are missing. Neither causes robot action. Tolerances illustrative not real-world safety settings. Three source hashes frozen before full grid, unchanged for replica.

Conditions: clean, benign camera translation (.065/.035 m) and tilt, dim illumination, target shift (~59 mm), camera+target shift, one/both world references occluded, target tag occluded, same-color distractor, old image with truthful metadata, old image with renewed metadata, raised puck, within ±1.5 mm of boundary, detached target marker, displaced world marker, all world markers moving with target. Exact trial parameters/receipts reproducible via source and seeds.

## Combined fresh results
Positive = 2-D predicate supported, negative = contradicted, unknown = no determination. Correct negative = actual negative called negative; false confirmation = actual negative called positive. Unknown never silently counted as negative.

### Fixed planar (280 true, 400 false)
| Method | Correct positive | False confirmation | Correct negative | Incorrect negative | Unknown |
|---|---:|---:|---:|---:|---:|
| Static initial calibration |169|85|289|91|46|
| Target-relative mapping, incorrectly used as fixed |169|123|204|63|121|
| Target+world refs |99|63|225|83|210|
| Target+world+metadata (guarded fixed) |99|43|225|67|246|

Guard nearly halves false confirmation count (85 to 43); correct positive count drops 169 to 99 and unknowns increase 46 to 246. Cost tradeoff in artificial stress grid, not universal improvement. Main and replicate independently gave 42 vs 21, and 43 vs 22 false confirmations.

### Relative planar (340 true, 340 false)
| Method | Correct positive | False confirmation | Correct negative | Incorrect negative | Unknown |
|---|---:|---:|---:|---:|---:|
| Static initial calibration |169|85|229|151|46|
| Target-relative mapping |229|63|204|63|121|
| Guarded target-relative |229|43|204|47|157|

Use correct task contract: imposing a fixed world target on a moving-target task incorrectly rejects valid placements.

### Concrete mechanisms
- Camera translation + tilt, 40 actual positive placements: static baseline 0/40; relative marker 40/40; guarded fixed 30/40, abstains on 10 with weak world geometry.
- Target shift alone + camera-and-target shift, 80 fixed-task failures: guarded fixed correctly contradicts 80/80; relative check appropriately confirms all 40 positive relative outcomes if allowed to follow target.
- Truthfully stale images: all 40 cases abstain under metadata guard; static made 20 false confirmations. **Retimestamped** images with same content and apparently fresh sequence remain indistinguishable; 20 false confirmations on 40 cases.
- Common reference shift: all references move with target, look internally consistent. Seed 20 estimated target displacement 1.19 mm against actual ~59 mm, world fit max error 0.60 px. Guard accepts 20 false fixed-task outcomes in 40 cases. Geometry cannot attest that world anchor is physically fixed.
- 19/40 raised-puck cases appear positive to fixed planar guard despite being above nominal resting plane; false for resting-height proxy. Plane position insufficient. Contract consumer returns unknown for wider task.
- Near-boundary: frozen guard gives 3 false positive and 10 incorrect negatives out of 40 cases. Homography not exact. On clean cases some outside puck poses occlude a tag.
- Target tag slip makes relative-only mapping confirm false placement; fixed contract catches apparent displacement but incorrectly rejects actual successful placement. One world tag moved: low reprojection error may persist and correct placements can be rejected. No independent proof of tag attachment.
- All 43 fixed-planar false confirmations are renewed stale metadata (20), common reference shifts (20), and boundary geometry (3). Not field prevalence.

Run illustrations.py after reproducing the study to generate rendered examples (synthetic originals, not robot photographs or dynamics).

## Small reusable receipt consumer
contract.py returns positive/negative/unknown with reason and declared scope. Unsupported/height task, missing object, ambiguous reference, invalid metadata, and nonfinite coordinates return unknown. Consumes an already-produced receipt; not source authentication, actuator, or proof of release. No-margin contract exactly reproduces frozen guarded plane outputs on 340 primary cases.

Post-hoc sensitivity on primary derived data only: ±2 mm boundary band changes fixed guard false confirms 21→20, positive confirms 49→47; relative false confirms 21→20, positive confirms 114→112. Larger margins reduce coverage and leave remaining 20 false confirmations due to reference/timestamp assumptions. Not validated uncertainty bounds. Resting height always abstains without independent height/support. Intended refusal to overclaim, not solving task verification.

13 tests pass: benign camera shift, target movement and contract scope, marker/object ambiguities, stale sequence/time, and explicit counterexamples for common reference movement, height, and identical image/metadata. Expected false positives in tests deliberately document limits. No hardware.

## Prior work and evidence of demand
- [OpenCV ArUco boards docs](https://github.com/opencv/opencv/blob/5.x/doc/tutorials/objdetect/aruco_board_detection/aruco_board_detection.markdown) and [AprilTag](https://april.eecs.umich.edu/software/apriltag) provide mature fiducial detection/localization. Not a new tracker.
- [AprilTag ROS issue #160](https://github.com/AprilRobotics/apriltag_ros/issues/160) reports changing fixed-tag pose across viewpoints, practical interest in reference reliability. Different library/symptom, not reproduced. [ROS geometry2 #769](https://github.com/ros2/geometry2/issues/769) discusses static-cache success behavior, closed upstream; not reproduced.
- [ROSMonitoring](https://autonomy-and-verification.github.io/tools/ros-mon) and [NASA Ogma](https://space-ros.github.io/docs/rolling/Related-Projects/Ogma.html) are existing runtime-verification projects. No claim of no competition.
- [Current LeRobot camera docs](https://github.com/huggingface/lerobot/blob/main/docs/source/cameras.mdx) describe read, async_read, read_latest(max_age_ms), already checking buffer age. [OpenCV source](https://github.com/huggingface/lerobot/blob/main/src/lerobot/cameras/opencv/camera_opencv.py) and [RealSense source](https://github.com/huggingface/lerobot/blob/main/src/lerobot/cameras/realsense/camera_realsense.py) expose background frame access. Do not assume stale frame bug or rebuild age checks without pinned-source review. Current docs reviewed via public search; no claim same version as prior experiments.

## Next step
**Pivot from synthetic marker scenes to actual observation provenance.** Inspect pinned LeRobot and/or ROS camera adapters for what is observable: capture vs receipt timestamp, frame sequence, repeated frame semantics, clock domain, camera identity, time synchronization with command acknowledgment. Build mock-camera regression harness; compare existing freshness semantics with minimal producer-to-consumer evidence record, include legitimate static images and replayed/renumbered samples. Look for real upstream gap; if already handled retain only regression or stop. Useful software-first artifact would state what agent can independently verify and return unknown when provenance absent, not certify every action. If source unavailable choose another adapter, not repeated scene tuning.

## Reproduce (CPU)
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    sha256sum -c frozen.sha256
    LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl .venv/bin/python study.py
    LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl .venv/bin/python replicate.py
    .venv/bin/python contract.py
    LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl .venv/bin/python -m unittest -v test_study
    LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl .venv/bin/python illustrations.py

Headless EGL/Mesa required; asserted llvmpipe/softpipe. Run the scripts from this directory. study.py regenerates the primary per-case scalar outcomes and receipts; the repository includes the combined aggregate, per-scenario replica totals, and contract sensitivity, not individual images or the large primary result file. Geometry XML generated from scene.py; no external simulator models/weights needed. staged_examples.jpg generated after experiments.
