# What we found in the recordings

[Run Inspect](INSPECT.md) · [Experiments](experiments/) · [Research agenda](RESEARCH.md) · [Back to the toolkit](README.md)

## Can a picture tag tell us whether a pickup worked?

[Two SO-101 wrist pictures had identical tags](experiments/concept_tags/) even though one showed the pen in the gripper and the other showed it outside. On 44 final pictures, a classifier using on/off tags agreed with 30 recorded outcomes. Tiny color thumbnails agreed with 42. This was one familiar setup. Keep the pictures available for review.

## When does a robot’s attempt end?

[We traced 100 exported attempts back to their original evaluations](experiments/review_endpoints/). Frame numbers and gripper readings matched, yet including the time after the reviewed stop changed six gripper flags in 50 marker attempts. None changed in 50 nut placements. Keep the reviewed stopping point with each attempt when exporting data.

An AI-generated checklist and a short task description each matched 64 of 70 operator labels. In a separate exploratory test using a written definition, the AI majority matched 54 when the final picture came from the task stop and 70 when it came from the last valid frame. Later pictures may reveal the human reset. The same two tasks were reused and 30 timeouts were set aside.

## Can the last picture hide a successful attempt?

In [67 physical SO-101 placements recorded by Shisso Robotics](experiments/review_timing/), every false alarm from the last picture came from a clip with a marked operator reset. Checking the start and end of the final four seconds cut false alarms from 10 to 3. It flagged all 23 recorded failures, but none of them ever looked successful to the check. A later drop remains an open test. These are new measurements on public videos.

## When does a missing picture matter?

In [eight controlled examples](experiments/inspect_comparison/), we put numbers in the pictures to see exactly what the training software returned. A loss at picture 6 shifted 34 of 40 pairs. Repeating a later picture hid the shortage while leaving 24 pairs wrong. A genuine pause raised the same repeat alert with no wrong pairs.

A [separate SmolVLA replay](experiments/camera_slots/LAG.md) tested a hypothetical one-frame camera offset in a model that had already been trained. Arm prediction error rose five times and fell five times. That test cannot tell us what would happen if we trained on the damaged recording.

## Three checks to try before retraining

**Did each command get the right picture?** After a dropped-image warning, inspect the whole recording. In a controlled LeRobot test, losing one image left **9 of 40 commands** paired with the wrong picture. Tested in isolation, a proposed check of recording times accepted the faulty recording. [Reproduce the drop](experiments/video_boundary/) · [H-Brian’s comment on LeRobot PR #4989](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7886715152)

**Did a still sensor really move?** Across three public datasets, 15 of 51 perfectly constant sensor or command channels had saved statistics suggesting variation. We recalculated the statistics from the original readings. The LeRobot revision we tested showed apparent variation in **1 of 51** constant channels. The proposed calculation in [LeRobot PR #4704](https://github.com/huggingface/lerobot/pull/4704) showed **0 of 51**. [Check the arithmetic](experiments/action_replay/#follow-up-on-current-source) · [H-Brian’s comment on LeRobot issue #5289](https://github.com/huggingface/lerobot/issues/5289#issuecomment-7886723844)

**Which camera is on the wrist?** Sampling five images per view identified the wrist view in **101 of 102 recordings**, with one false alarm. Just three setups supplied the recordings, including 50 clips from a single labeling error. Our read-only tool compares three sampling schedules. It identified 97 correctly and flagged five as uncertain. Inspect both clips before changing labels. [Try two clips](experiments/camera_sampling/#try-two-clips) · [See what swapping cameras changed](https://rumirobotics.com/camera-views/) · [Two cameras but three inputs?](experiments/camera_slots/)

## We found little overlap in a filtered sample of robot recordings

If a robot practices on recordings that appear in its test, its score can be misleading. We looked for that risk in public SO‑100 and SO‑101 collections.

- [None of 48 datasets](examples/SURVEY.md) had overlapping time intervals in the same camera file. Only [1 of 325 dataset pairs](examples/SURVEY.md) shared complete sequences of joint readings and commands. We already knew [those two releases](MIX.md#try-the-real-examples) were related.
- [Our attempt to recover recording IDs](examples/CONTINUITY.md) produced too many false links under one rule and missed every complete mug recording under the stricter rule.
- Giving two simple models other clips from the same recording [didn’t consistently improve their predictions](examples/MUG_ERROR.md). Both used joint readings alone.

**We paused the standalone leakage detector.** The file layout requirement alone excluded 269 of 400 search results. The study cannot tell us how common accidental overlap is. Keep each original recording together when splitting training and test data. Zero matches cannot establish that recordings are independent.

**When do copies matter?** In two earlier xArm studies, [doubling the entire training set](studies/xarm-push/) changed the total by one successful push in 800 attempts. [Putting test videos into training](studies/xarm-video/) changed which classifier scored higher overall. The ranking varied across training runs.

## Current priorities

- **Robot learning and evaluation.** Which demonstrations help an arm learn? Does a closer match to recorded commands translate into more successful pickups?
- **Simulation and reality.** Which results change when we switch simulators or change the scoring rule? We still need to test how well those results predict real movements.
- **[Field Notes](FIELD_NOTES.md)** document ongoing investigations of bugs and unexpected results, including the two LeRobot checks above.

Our [research agenda](RESEARCH.md) separates those two active topics from four exploratory questions, including how far small local models can go. The [research library](https://rumirobotics.com/library/) distinguishes our experiments from source checks and recounts of other teams’ results. [Repeat the checks](REPRODUCING.md) or [browse the evidence](evidence/).

## What we leave out for now

We don’t train a general-purpose robot model, rank robots, or certify hardware safety. We distinguish what a model predicted from what a simulated arm achieved. Our [experiments](experiments/) include a camera study where those measures tell different parts of the story.
