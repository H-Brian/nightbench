# Nightbench

**Nightbench is an open-source toolkit from [Rumi Robotics](https://rumirobotics.com/) for people building and testing affordable robot arms.** We study what happens between an instruction like “pick up the cube” and the movement an AI model chooses. We check the camera views it received, the commands it predicted and what happened when a simulator ran them.

[How language models fit into robotics](https://rumirobotics.com/primer/) · [Explore the camera study](https://rumirobotics.com/camera-views/) · [Try Nightbench on Hugging Face](https://huggingface.co/spaces/H-Brian/nightbench) · [Browse the evidence](evidence/) · [Training guide](TRAINING.md)

## Before retraining, check which picture goes where

A **vision-language-action model (VLA)** uses images and an instruction to predict robot commands. If the wrist and table feeds reach the wrong inputs, both pictures can look fine while the commands change. We held the words fixed and swapped the views.

- **Check the clips.** A [read-only Python check](experiments/camera_sampling/) used five images per view to identify the wrist camera in **101 of 102 recordings**. There were just three setups, including 50 clips from one reported labeling mistake. The check raised one false alarm. Inspect the video before relabeling.
- **Check the commands.** On 20 eraser recordings from the training source, one SmolVLA model matched the recorded movements more closely with the intended views every time. Swapping them multiplied the error over 50 commands by a median of **8.25**. An ACT model gave essentially tied errors. [Recount the paired comparisons](experiments/camera_routing/).
- **Check the task.** In a separate cube simulation, a different SmolVLA lifted the cube **once in five starts with each order**. Different starts succeeded. A better prediction score alone cannot establish better task performance. [See how the scoring rule changes the result](experiments/camera_routing/#a-separate-cube-simulation).

A [separate timing experiment](experiments/visual_timing/) used a simple simulated gripper. A well-timed second image matched seven looks on 64 shifted pickups. Late pushes defeated both schedules. No language model controlled that gripper.

## Current priorities

- **Language and action.** Separate the job of a large language model (LLM) that helps choose a goal from the job of a robot policy that turns observations into movements. Test one input at a time.
- **Software reliability.** Reproduce a specific failure, compare it with a working example and check whether a proposed fix changes the outcome.
- **Model behavior.** Use the same recorded scenes to see which predicted commands change when a sensor reading or software setting changes.
- **Independent verification.** Revisit published claims and test how much the result depends on the simulator, software version or definition of success.

We choose projects around a decision someone faces. Can we reproduce the problem with public examples? Is there a simple comparison? Can someone rerun the check after the next release? We publish methods, limits and negative results.

Our next question is about instructions. With two objects in the same scene, does changing only the words change which one a model reaches for? The camera tests did not measure language understanding. The [lab’s longer-term questions](https://rumirobotics.com/#plans) include testing on affordable hardware and using AI agents to reproduce results.

## What we leave out for now

We use public recordings, software tests and simulation. We haven’t run our own physical trials. A change in a predicted command alone cannot tell us whether a real arm will pick up the object. We distinguish our own trials from [recounts of other teams’ results](evidence/).

We aren’t building a general-purpose robot model, ranking robots or certifying hardware safety. Our dataset tools and [training experiments](experiments/) remain available. We’ve paused the standalone leakage detector and will revisit data collection methods when they address a specific problem builders encounter.

## More tools and studies

[Inspect a dropped frame](https://rumirobotics.com/video-boundary/) · [Open Replay](https://rumirobotics.com/replay/) · [Try Input Lab](https://rumirobotics.com/input-lab/) · [Hugging Face findings](https://h-brian-nightbench.static.hf.space/#findings)

## What does a training batch contain after a camera image is dropped?

We forced LeRobot 0.7.1 to lose one camera image while keeping every command. With the usual 30 slots in the video queue, **9 of 40 commands got the wrong picture**. The last command got the first picture of the next recording. All 40 matched in the control.

If the recorder warns about a dropped image, review the whole demonstration. Skipping just the final command can leave earlier mismatches. We found no matching timing pattern in 6,681 public recording boundaries. That check used metadata alone and could miss other errors.

[Run the local check and inspect the controlled test](experiments/video_boundary/) · [Current-source check and review of upstream validation](experiments/video_boundary/#follow-up-on-current-source)

## Can an exactly constant sensor have a positive saved spread?

On three pinned public robot datasets, 51 sensor and command channels stayed exactly constant. The published statistics assigned positive spread (how much readings vary) to 15 of those channels. The LeRobot source revision we tested gave one of the 51 a positive spread when we recomputed the statistics. The proposed fix in PR 4704 gave all 51 zero spread. Correcting a statistic does not establish a safe input scale or improve a trained policy. [Upstream PR](https://github.com/huggingface/lerobot/pull/4704) · [Our source check](experiments/action_replay/#follow-up-on-current-source).

The Replay experiment also measures how a model responds to hypothetical sensor shifts. The larger shift was borrowed from a different sensor. Its real-world frequency and task impact remain unknown.

[Explore 48 scenes](https://rumirobotics.com/replay/) · [Run the experiment](experiments/action_replay/) · [Which recordings set a model’s scale?](experiments/action_replay/scope/)

## We found little overlap in a filtered sample of robot recordings

When a robot practices on a recording that also appears in its test, its score can be misleading. We looked for two signs of that risk in public SO‑100 and SO‑101 search results. We also tested whether we could recover missing recording IDs and whether related clips made prediction easier.

| Question | What we found |
| --- | --- |
| Did clips share video frames? | [0 of 48 datasets](examples/SURVEY.md) had overlapping time intervals in the same camera file. |
| Did two datasets contain identical movements? | [1 of 325 pairs](examples/SURVEY.md) shared whole sequences of joint readings and commands. All 249 matches came from [two related releases](MIX.md#try-the-real-examples) we already knew about. |
| Can motion alone reconstruct the original recordings? | A permissive rule recovered 35 of 50 complete mug recordings. When the true neighbor was absent, it made a false link in all 300 control trials. The strict rule made none in that control, recovered **0 of 50** complete recordings and [made errors on other datasets](examples/CONTINUITY.md#other-recordings-and-stress-tests). |
| Did seeing other clips from the same recording help? | [Neither predictor improved consistently](examples/MUG_ERROR.md). Across three pairings, average command error rose 0.11% for a linear model and fell 1.93% for nearest neighbor. Both effects changed sign across pairings. |

**Our decision.** We paused work on a standalone leakage detector. Keep the original recording IDs when you split demonstrations into training and test sets. If those IDs are missing, inspect possible matches manually. **Zero matches cannot establish that recordings are independent.**

Of 400 search results, 269 lacked the required file layout. Size limits narrowed the sample further. The motion comparison covered 26 datasets. Overlap alone cannot show what went into training, and the predictors used joint readings only. These tests cannot tell us how often accidental leakage happens in robotics or how it affects a camera-controlled arm.

[Sample and exclusions](examples/SURVEY.md) · [Recording reconstruction](examples/CONTINUITY.md) · [Prediction experiment](examples/MUG_ERROR.md)

## What did we actually verify?

The [ten research records](evidence/) distinguish checks of published artifacts from experiments we ran. Here are three examples.

| Check | Evidence and limits |
| --- | --- |
| [FastWAM image scaling](evidence/sources/README.md#check-the-fastwam-example) | We downloaded the pinned model settings and checked how sample pixels change. [The original report](https://github.com/huggingface/lerobot/issues/5116) predates our check. We did not run the full model. |
| [LIBERO simulator versions](evidence/sources/README.md#recount-a-result-a-maintainer-acted-on) | We recounted the [authors’ 50 paired results](https://github.com/huggingface/LIBERO/pull/6). The published totals were 47 and 35 successes. We did not rerun the robot policy. |
| [Stanford Can Paired](evidence/sources/README.md#paired-can-attempts) | We compared all 19,900 pairs of starts in the original file. Tiny rounding differences hid 16 of 100 likely scene pairs from exact comparison. The publisher kept all pairs together across the split. |

[Repeat the source checks](REPRODUCING.md) · [Read the simulation studies](evidence/README.md#try-it-in-a-minute)

## Which tool should I use?

- [Check camera timing](experiments/video_boundary/#what-to-check-before-training) after a dropped-image warning to find recordings that need a closer look.
- [Check a split](TOOLS.md#check-a-split) for shared video intervals or exact motion at clip edges.
- [Compare datasets with Mix](MIX.md) to see which movements repeat and how often they would be sampled.
- [Inspect sensor sensitivity](experiments/input_stress/) when one part of a robot stayed still during training. This experimental check estimates how a change in a reading reaches the model.
- [Trace a sensor change through a trained model](experiments/action_replay/) to see which commands respond. The interactive report uses saved predictions from one published two-arm model.
- [Review possible neighbors](examples/CONTINUITY.md#review-possible-neighbors) when recording IDs are missing. The experimental command never decides the split for you.

[Installation and three-clip demo](TOOLS.md#try-it-with-three-synthetic-clips) · [Experiments, including the SO‑101 pickup planner](experiments/)

## Have a result you can't reproduce?

Contact Rumi Robotics at [hbriandev@proton.me](mailto:hbriandev@proton.me) for questions, feedback or reproducible research ideas.

[Share one public example](https://github.com/H-Brian/nightbench/issues/new) with the result you expected, what happened, the exact dataset or model revision, and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
