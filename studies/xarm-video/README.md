# Can a training copy change which model wins?

**Nightbench case study · xArm video classification · December 19, 2026**

Imagine choosing a model to watch a robot arm and tell you whether it finished a task. One model sees only the last image. The other averages what it sees in eight images across the attempt. Which one would you trust on tomorrow's videos?

**In this experiment, the answer changed depending on whether the models had seen the videos during training.** The final-frame model led by 21 correct calls on familiar recordings. The eight-frame model led by 42 on the same recordings when they were new to the models.

![On familiar videos the final-frame model led 86.22% to 85.34%. On new videos the eight-frame model led 84.75% to 83.00%.](ranking.svg)

[Check the numbers](#check-the-numbers) · [Methods and retraining](METHODS.md) · [Results by training run](run/comparison.csv) · [Nightbench Mix](../../MIX.md)

## How did the test videos get into training?

We followed a [public course project](https://github.com/noryve-03/final_project/tree/2949adefe611a7a8d6f64fe6ec56ca36dcd45e05) that combined two LeRobot collections named [Push](https://huggingface.co/datasets/lerobot/xarm_push_medium_replay_image/tree/3a5e05ff2f34d592afbbc25065045fd08e9aca33/data/chunk-000) and [Lift](https://huggingface.co/datasets/lerobot/xarm_lift_medium_replay_image/tree/0b2a77b60b88d5a6e88cdca81fe5fb2c1daa3730/data/chunk-000). In the historical versions we checked, **1,600 entries contained 800 distinct videos**. Each video appeared twice.

The project split the entries into training, validation, and test sets. Training teaches the model. Validation helps select which version to keep. Testing is supposed to measure how well that version handles fresh attempts. Splitting by entry number allowed copies of the same video to land in different sets.

| Where the second copy went | Test entries |
|---|---:|
| Training | **132 of 160 (82.5%)** |
| Validation | 16 of 160 |
| Test itself | 12 of 160, forming six pairs |

This is one reconstructed evaluation. The original loader left the dataset versions open. The historical files agree with the saved lengths, rewards, and frame order. The results apply to those [specific files](manifest.json).

## What difference did a copy make?

Simply comparing the 132 familiar entries with the remaining 28 could be misleading. One group might contain easier attempts. We wanted to compare **the same video under both conditions**.

We paired recordings of the same length and outcome. For each pair, one training run got the first video and another got the second in the same training slot. Both runs judged both videos. We matched starting weights, example order, validation data, and training budget within each model type. We swapped 39 or 40 examples together in each group.

We could pair 798 of 800 videos. Three starting points gave us 2,394 decisions per condition for each model. The two models also summarize each image differently, so the results cannot isolate the effect of frame count alone. The models predicted whether the recorded task score ever reached −0.25. They never steered the arm.

| Model input | No training copy | Training copy | Accuracy gain |
|---|---:|---:|---:|
| Final frame | 1,987 correct | 2,064 correct | **+3.22 points** |
| Eight evenly spaced frames, averaged | 2,029 | 2,043 | **+0.58 points** |
| Last eight frames, averaged | 2,032 | 2,043 | +0.46 points |

For the final-frame model, familiarity changed 100 wrong calls to right ones and 23 right calls to wrong ones. The gain was positive in eight of ten groups and zero in two. With three [additional pairings and starting points](run/sensitivity.csv), the gain ranged from 2.5 to 4.3 percentage points.

**How much should we trust the ranking?** We planned to measure the gain for each model. We examined the ranking afterward. The first two models traded places in two of the three runs. In the third, the eight-frame model led both times. The pooled reversal survived leaving each group out of the score in turn, though one omission narrowed the familiar-video lead to a single correct call. Training sets overlap and each video contributes repeatedly. These are related observations.

## What if we keep recordings together from the start?

We also trained on 640 distinct recordings, used 80 for validation, and tested on 80. We rotated the test group ten times so all 800 videos had a turn. Each model received the same training budget as in the combined experiment.

| Evaluation | Final frame | Eight evenly spaced frames |
|---|---:|---:|
| Original combined test, 160 entries | 87.08% | 86.04% |
| Same 160 entries, copies removed from training and validation | 84.17% | 84.79% |
| Ten separate test groups, all 800 videos | 83.67% | 84.54% |

Keeping the original test intact left just 508 distinct training videos. Changing the split changes what the model can learn from, too. Use the paired test above to estimate the effect of familiarity. The eight-frame model led in six of ten separate test groups, and one group was enough to swing the overall ranking.

## Before comparing models

1. Check the **combined** collection for repeated recordings before assigning examples to sets. Different task names can hide the same images.
2. Put every copy of a recording in the same set. Count each distinct test recording once. Report how many recordings and entries remain.
3. If scores are close, rerun the comparison across several training starts and test groups. Report the results even when the ranking changes.

[Nightbench Mix](../../MIX.md#start-with-local-files) can flag exact matches in the arm's recorded movements. Check the camera inputs separately when the model watches video. For this study, [the image check](encode.py) compared the actual ordered image bytes used by the classifiers. Repeating examples within training alone is a different question.

## Check the numbers

From this repository's root, use Python 3.11 or 3.12. The first check reads the saved predictions with the standard library alone.

```sh
cd studies/xarm-video
python compare.py
```

With NumPy installed, `python check.py` checks the training assignments and the predictions behind the tables. See the [replication guide](METHODS.md) to rebuild the tables, verify the source data, or train the models yourself.

## Credit and scope

Freeman Irabaruta and Oliver Hime shared their [course project and predictions](https://github.com/noryve-03/final_project/tree/2949adefe611a7a8d6f64fe6ec56ca36dcd45e05). An [earlier community report](https://huggingface.co/datasets/lerobot/xarm_lift_medium_image/discussions/2) raised the Push and Lift mismatch. Nightbench independently tested its effect on two of the project's baseline classifiers. All **1,440 yes/no decisions** matched when we retrained those baselines on the original splits. Some probabilities and two checkpoint choices differed.

The final row of the paired test is our additional averaging experiment. The original project's larger attention model learns how to combine frames. We checked its archived scores only. Its response to training copies remains unknown. This case study measures video classification on one collection. It cannot tell us how often this happens elsewhere or whether a robot would perform better in the physical world.
