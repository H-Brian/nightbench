# Field Notes

[Ongoing investigations](https://rumirobotics.com/field-notes/) from Rumi Robotics. Each starts with a problem a builder can check. The links to LeRobot discussions lead to our own reports under H-Brian.

**Try stopping just above the target.** Compare the score before and after release. Our horizontal-only judge gave identical scores in all 500 scripted pairs. Check what your sensors can actually distinguish. [Study and code](experiments/success_judge/)

## The video opens but the training example fails

[Inspect can now request each picture for selected episodes](INSPECT.md#check-the-pictures-for-specific-commands). Both readers failed on four left-wrist clips and loaded the next two. [See the exact command ranges and controls](experiments/camera_reads/).

## A camera picture can cross a recording boundary

The [independent reproduction](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929) showed a command receiving the next episode’s picture. Our synthetic regression still matters. We [withdrew the blanket rejection](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7937652957) because it would block deliberate overlap too. We also tested real-data export and found that a default re-encode altered one camera view; a verified lossless retry preserved the decoded samples. Robo-JEPA ordinal-reader tests exposed complementary count-neutral mispairing cases. [Code, results, limits, and sources](experiments/upstream_data_verification/). No automatic repair, no physical trials, no estimate of prevalence.

## Editing and merging recordings can change which pictures a command gets

**Keep the original recordings and verify the newly merged copy.** We reproduced [LeRobot issue #5576](https://github.com/huggingface/lerobot/issues/5576) using two sets of real published recordings whose videos used different timestamp units. We deliberately constructed the problematic join. Of 2,668 recorded commands, 241 matched their immediate source, 2,426 raised reader exceptions, and command 2,250 loaded both images from command 256. Keeping files separate preserved all 2,668 in both orders. Both proposed clock fixes also matched every forward command; reverse patch outputs were sampled.

An extra-frame case in the unmerged public dataset failed editing even though all 575 commands in the three affected episodes matched the declared picture times. Selecting the same episodes at read time worked without changing files.

[Read the study and try the timing diagnostic](experiments/merge_intervals/) · [Proposed fix #5461](https://github.com/huggingface/lerobot/pull/5461) · [Proposed fix #5579](https://github.com/huggingface/lerobot/pull/5579)

## One dropped picture put nine commands out of sync

**After a drop warning, inspect the whole recording.** The LeRobot team had already [documented the risk of losing synchronization](https://github.com/huggingface/lerobot/pull/4462). We tested whether a [proposed check of recording times](https://github.com/huggingface/lerobot/pull/4989) would catch one way this can happen.

We deliberately stalled a streaming video recorder with a 30-slot queue. It dropped one image and warned us. Two video readers paired **9 of 40 commands** with the wrong image. The final command got the next recording’s first picture. All 40 matched in the clean comparison.

The proposed check accepted both the faulty case and the clean comparison. The last requested time landed exactly at the next recording’s start, and the check allowed equality. Even skipping the last command would leave eight earlier mismatches. We tested the proposed method in isolation. We didn’t train a model.

On December 21, [another contributor reported a reproduction through the full LeRobotDataset and PyTorch DataLoader path](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929) with the proposed change integrated. On two synthetic recordings, a three-step window selecting A alone returned picture IDs 38, 39, and 100 for actions 37, 38, and 39, all marked as unpadded. They also tested a complete standalone clip with an inclusive end timestamp. Credit to gangj277 for that extension. The PR remains open at the time of this note.

A separate screen of 6,681 public recording boundaries found no matching timing pattern. It used metadata alone, so we don’t know how often this happens.

[H-Brian’s report on PR #4989](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7886715152) · [Reproduce the test](experiments/video_boundary/#follow-up-on-current-source) · [Inspect the pairs](https://rumirobotics.com/video-boundary/)

## A still sensor appeared to vary

**If the recorded minimum and maximum match, check the arithmetic before interpreting the result as movement.** Rounding can give identical readings a positive standard deviation, a measure of how much the values vary.

[LeRobot PR #4704](https://github.com/huggingface/lerobot/pull/4704) already included tests of constant values. We compared the calculations on the same 51 constant sensor and command channels from three public datasets.

| Source | Constant channels showing apparent variation |
| --- | ---: |
| Statistics saved by the publishers | 15 of 51 |
| LeRobot calculations at `7b8becc` | 1 of 51 |
| Proposed calculations at `8b9f135` | 0 of 51 |

The bottom two rows compare the code directly. We ran the statistics functions in isolation. These results leave open how a model should scale a new reading if the joint eventually moves. We measured no physical task performance.

[H-Brian’s report on issue #5289](https://github.com/huggingface/lerobot/issues/5289#issuecomment-7886723844) · [Repeat the calculation](experiments/action_replay/#follow-up-on-current-source) · [Explore the separate hypothetical offset test](https://rumirobotics.com/replay/)

[Search the research library](https://rumirobotics.com/library/) · [Share a reproducible issue](https://github.com/H-Brian/nightbench/issues/new)
