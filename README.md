# Nightbench

**Independent checks of robot-learning results for people building datasets and publishing benchmarks.** We test whether a reported score holds up when you change the training examples, the test split or the simulator. Each report explains what we ran and what remains uncertain.

[Rumi Robotics](https://rumirobotics.netlify.app/) · [Open Replay](https://rumirobotics.netlify.app/replay/) · [Try Input Lab](https://rumirobotics.netlify.app/input-lab/) · [Browse the evidence](evidence/) · [Explore the results on Hugging Face](https://h-brian-nightbench.static.hf.space/#findings) · [How robots learn from examples](TRAINING.md)

## Can one missing picture change what a robot learns from?

We forced LeRobot 0.7.1 to lose one camera image while keeping every command. With the usual 30 slots in the video queue, **9 of 40 commands got the wrong picture**. The last command got the first picture of the next recording. All 40 matched in the control.

If the recorder warns about a dropped image, review the whole demonstration. Skipping just the final command can leave earlier mismatches. We found no matching timing pattern in 6,681 public recording boundaries. That check used metadata alone and could miss other errors.

[Run the local check and inspect the controlled test](experiments/video_boundary/)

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

## Can a parked wrist change the other arm’s plan?

In [Nightbench Replay](experiments/action_replay/), we showed a trained model the same three camera views of a robot placing a can in a cup holder. We changed one reading on the parked wrist and compared the right arm’s next command with the one the operator recorded.

The smaller change barely affected the typical error. A larger, hypothetical change increased error in all 16 recordings. We borrowed that larger step from a different sensor. We don’t know how often a parked wrist would shift that much or whether the robot would drop the can.

[Explore 48 scenes](https://rumirobotics.netlify.app/replay/) · [Run the experiment](experiments/action_replay/) · [Which recordings set a model’s scale?](experiments/action_replay/scope/)

## What did we actually verify?

The [ten research records](evidence/) distinguish checks of published artifacts from experiments we ran. Here are three examples.

| Check | Evidence and limits |
| --- | --- |
| [FastWAM image scaling](evidence/sources/README.md#check-the-fastwam-example) | We downloaded the pinned model settings and checked how sample pixels change. [The original report](https://github.com/huggingface/lerobot/issues/5116) predates our check. We did not run the full model. |
| [LIBERO simulator versions](evidence/sources/README.md#recount-a-result-a-maintainer-acted-on) | We recounted the [authors’ 50 paired results](https://github.com/huggingface/LIBERO/pull/6). The published totals were 47 and 35 successes. We did not rerun the robot policy. |
| [Stanford Can Paired](evidence/sources/README.md#paired-can-attempts) | We compared all 19,900 pairs of starts in the original file. Tiny rounding differences hid 16 of 100 likely scene pairs from exact comparison. The publisher kept all pairs together across the split. |

[Repeat the source checks](REPRODUCING.md) · [Read the simulation studies](evidence/README.md#try-it-in-a-minute)

## Which tool should I use?

- [Check a split](TOOLS.md#check-a-split) for shared video intervals or exact motion at clip edges.
- [Compare datasets with Mix](MIX.md) to see which movements repeat and how often they would be sampled.
- [Inspect sensor sensitivity](experiments/input_stress/) when one part of a robot stayed still during training. This experimental check estimates how a change in a reading reaches the model.
- [Trace a sensor change through a trained model](experiments/action_replay/) to see which commands respond. The interactive report uses saved predictions from one published two-arm model.
- [Review possible neighbors](examples/CONTINUITY.md#review-possible-neighbors) when recording IDs are missing. The experimental command never decides the split for you.

[Installation and three-clip demo](TOOLS.md#try-it-with-three-synthetic-clips) · [Experiments, including the SO‑101 pickup planner](experiments/)

## Have a result you can't reproduce?

[Share one public example](https://github.com/H-Brian/nightbench/issues/new) with the result you expected, what happened, the exact dataset or model revision, and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
