# Field Notes

[Ongoing investigations](https://rumirobotics.com/field-notes/) from Rumi Robotics. Each starts with a problem a builder can check. The links to LeRobot discussions lead to our own reports under H-Brian.

## One dropped picture put nine commands out of sync

**After a drop warning, inspect the whole recording.** The LeRobot team had already [documented the risk of losing synchronization](https://github.com/huggingface/lerobot/pull/4462). We tested whether a [proposed check of recording times](https://github.com/huggingface/lerobot/pull/4989) would catch one way this can happen.

We deliberately stalled a streaming video recorder with a 30-slot queue. It dropped one image and warned us. Two video readers paired **9 of 40 commands** with the wrong image. The final command got the next recording’s first picture. All 40 matched in the clean comparison.

The proposed check accepted both the faulty case and the clean comparison. The last requested time landed exactly at the next recording’s start, and the check allowed equality. Even skipping the last command would leave eight earlier mismatches. We tested the proposed method in isolation. We didn’t train a model.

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
