# Nightbench experiments

[Research agenda](../RESEARCH.md) · [Field Notes](../FIELD_NOTES.md) · [Search the research library](https://rumirobotics.com/library/)

We study robot learning and evaluation, and test how simulation results depend on the setup. Our [ongoing Field Notes](../FIELD_NOTES.md) cover software issues that builders can investigate independently. We use recordings, software tests, and simulation. We haven’t run physical arm trials.

## Where to start

- **Can an SO-101 learn to place a cube from demonstrations with timing errors?** [Compare an ACT policy before and after correction](act_place/).

- **Do timing repairs improve task completion?** [Run the closed-loop cube push](demo_budget/CLOSED.md) with matched starts.

- **Does fixing a timing shift help learning?** [Compare original, shifted, and corrected training commands](motion_index/LEARNING.md) on untouched SO-101 recordings.

- **Which stream slipped?** [Estimate timing shifts from camera, joint, and command motion](motion_index/SYNC.md).

- **Frozen command or deliberate hold?** [Test command faults](command_faults/) with paired pauses and delays already present at the start of the recording window.

- **Can a tag tell you the robot picked up a pen?** [Compare tiny pictures, image vectors, and named concepts](concept_tags/) on the same 44 recorded attempts. Includes a separate test of sorting written failure explanations.

- **Who gave each command?** [Check whole action sequences for human takeovers](training_targets/). See how much the predictions changed when we trained with and without the corrections.

- **Did the gripper reopen during the attempt?** [Compare the task stop with the end of the recording](review_endpoints/). Check exported evaluation data against the original and see how the last picture affects AI judgments.

- **Did the robot succeed before the scene was reset?** [Compare the last picture with a short window](review_timing/). Includes a small-model comparison, two historical label corrections, and a check for misleading shortcuts.

- **Before training**, [try Inspect](../INSPECT.md), [compare three tools on eight recordings](inspect_comparison/), or [see how a one-frame shift changed commands](camera_slots/LAG.md).
- **A video opens but a training batch fails?** [Check the requested times, views, and command ranges](camera_reads/).
- **Edited or merged recordings?** [Compare actual command and camera pairs, editing failures, and possible remedies](merge_intervals/). Includes a read-only local timing prototype and counterexamples.
- **Dropped an image?** [Inspect the training batch](video_boundary/#follow-up-on-current-source) and see why a proposed check accepted a recording with nine mismatched commands.
- **A still sensor appears to move?** [Compare the statistics](action_replay/#follow-up-on-current-source) on three public datasets before investigating the model’s response to a hypothetical offset.
- **Camera labels look wrong?** [Check two clips](camera_sampling/#try-two-clips) and review uncertain results by eye.

[Why we paused the standalone leakage detector](../STUDIES.md#we-found-little-overlap-in-a-filtered-sample-of-robot-recordings) · [Current priorities](../STUDIES.md#current-priorities) · [Evidence registry](../evidence/)

## From words and images to commands

**Exploratory language-to-skill test:** [small local model vs. conventional rules and text classifiers](model_specializer/). A text classifier completed 43 of 64 ordinary simulated tasks; the original SmolLM2-135M completed 16. It failed all 16 indirect instructions. The task uses four fixed skills and a coordinate-aware pusher, not an articulated arm. The model never sees camera images.

A robot can get the right instruction and the wrong camera views. We fixed the instruction within each task and changed which picture reached each input. These tests measure the effect of camera assignment. The camera tests do not measure language understanding.

| Builder’s question | Method | Evidence |
| --- | --- | --- |
| Which view is on the wrist? | [Compare changes across a handful of frames](camera_sampling/) | Read-only local check, pinned public videos, and 102 pairs across three setups |
| Did swapping views change predictions or pickups? | [Compare SmolVLA and ACT, then inspect a different SmolVLA in simulation](camera_routing/) | Saved results from real model inference and five paired simulated starts, with code to recount the measurements |
| The model lists three cameras. Should I supply a black picture? | [Compare omission, masking, and visible fillers](camera_slots/) | 7/20 simulated pickups with two images, 0/20 with black added. A second model changed its commands on recorded examples. |
| Would a later picture help? | [Try different observation times](visual_timing/) | Rerunnable MuJoCo experiment with 736 simulated attempts and a rule-based gripper |

[Illustrated AI primer](https://rumirobotics.com/primer/) · [Interactive results](https://rumirobotics.com/camera-views/)

## What does a training batch contain after a picture is dropped?

We forced LeRobot 0.7.1 to lose one camera image while keeping every command. With streaming enabled and the usual 30 slots in the video queue, **9 of 40 commands got the wrong picture**. The last command got the first picture of the next recording. All 40 matched in the control.

If the recorder warns about a dropped image, review the whole demonstration. Skipping just the final command can leave earlier mismatches. We found no matching timing pattern in 6,681 public recording boundaries. That check used metadata alone and could miss other errors.

[Run the local check and inspect the controlled test](video_boundary/)

## Does changing a parked joint reading affect the moving arm?

[**Nightbench Replay**](action_replay/) holds three camera views fixed and changes a single reading in a published two-arm model. Compare 48 recorded scenes and inspect the commands for the other arm. The larger shift was hypothetical and came from a different sensor. The experiment also includes [a check of which demonstrations supplied a model’s scaling settings](action_replay/scope/). These are offline checks. We have no physical success measurement.

## How much does a model magnify a sensor change?

[**Nightbench Input Lab**](input_stress/) checks how much a model's input settings amplify a small change in a sensor reading. Try it offline with your own statistics or explore how two models responded to the same hypothetical change on real cup recordings.

## What should I collect next?

[**Nightbench Next**](so101-next/) suggests where to place a cube for the next few SO-101 pickups. Start with **even spacing**. Use **Fill gaps** to tailor the next distances to the ones you have already covered. The planner works before training a model and uses no success labels.

In the main simulation, filling gaps produced 1,888 lifts in 1,920 attempts. Even spacing produced 1,886 and random placement 1,813. The estimated difference between the two structured plans was +0.10 percentage points, with a 95% interval from −0.42 to +0.57. That leaves the advantage of personalization unresolved. Even spacing did better when choosing from the archive.

[Stanford’s Mulligan](https://mulligan.page/) already uses distant starting states to improve coverage. We tested a simplified, distance-only approach. The model was given the cube’s starting coordinates. We have not tested this on a camera-based policy or physical arm.

- [Planner and code](so101-next/) · [Placement choices](so101-next/collection.csv) · [23,040 trial outcomes](so101-next/trials.csv)
- [Two replays with opposite outcomes](so101-next/Nightbench-Next.mp4) · [Protocol](so101-next/plan.md)

## Earlier studies

Open [Nightbench on Hugging Face](https://huggingface.co/spaces/H-Brian/nightbench) or download the HTML files below from GitHub and open them locally. These are self-contained reports with saved numbers. Changing a filter recalculates the displayed results without training a new model. The source links and scope of each study are inside the reports.

| Question | Result | Interactive report |
| --- | --- | --- |
| Can arm movements reveal a successful pickup without its score? | The top 25 were successful pen pickups. Clip length alone found 24. The rule failed to trigger in two green-cube collections. In a separate cube simulation, changing one long reach in the training set helped on fresh scenes. | [SO-101 pickup selection](reports/Nightbench-SO101.html) |
| How many demonstrations should a camera-based xArm model use? | The top 80 scored 400 hits out of 800, compared with 237 for all 640 and 418 for the top 160. These were new test scenes, so the totals differ from the [earlier xArm experiment](../evidence/xarm/). | [xArm selection study](reports/Nightbench-xArm.html) |

The two earlier studies are report snapshots. The Next directory includes the working planner, training code, and simulation protocol. The archive in the SO-101 selection report also supplied the new study’s simulated teacher. The two results share source data.
