# Nightbench

**Nightbench is the open-source toolkit of [Rumi Robotics](https://rumirobotics.com/), an independent robotics research lab.** We test AI models, investigate robotics software and share checks that builders of affordable robots can repeat. So far we’ve used software, public recordings and simulation. We haven’t run our own physical robot trials.

[Try the browser tools](https://huggingface.co/spaces/H-Brian/nightbench) · [Install and run the demo](TOOLS.md#try-it-with-three-synthetic-clips) · [AI primer](https://rumirobotics.com/primer/) · [Training guide](TRAINING.md)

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

We don’t train a general-purpose robot model, rank robots or certify hardware safety. We distinguish what a model predicted from what a simulated arm achieved. Our [experiments](experiments/) include a camera study where those measures tell different parts of the story.

## Which tool should I use?

- [Inspect camera timing](experiments/video_boundary/#what-to-check-before-training) after a dropped-image warning.
- [Compare two camera views](experiments/camera_sampling/) before assigning them to a model.
- [Check a split](TOOLS.md#check-a-split) for shared video intervals or identical movements at clip edges. [Review possible neighbors](examples/CONTINUITY.md#review-possible-neighbors) manually when recording IDs are missing.
- [Compare datasets with Mix](MIX.md) to see which movements repeat and how often they would be sampled.
- [Try Input Lab](experiments/input_stress/) to estimate how input settings amplify a sensor change. [Replay](experiments/action_replay/) shows how one published two-arm model responded to hypothetical changes.
- [Explore the experiments](experiments/) for model comparisons, simulated pickups and the SO‑101 planner.

## Have a result you can't reproduce?

Contact Rumi Robotics at [hbriandev@proton.me](mailto:hbriandev@proton.me) or [share one public example](https://github.com/H-Brian/nightbench/issues/new). Include what you expected, what happened, the exact dataset or model revision and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
