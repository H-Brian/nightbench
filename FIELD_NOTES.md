# Field Notes

Independent investigations from [Rumi Robotics](https://rumirobotics.com/field-notes/). A small software bug can be worth tracing even when it falls outside the [research programs](RESEARCH.md).

## One dropped picture put nine commands out of sync

We forced LeRobot 0.7.1 to lose one image while recording streamed video. The recorder warned us. With a 30-slot queue, 9 of 40 commands loaded with the wrong picture and the last got the next recording’s first image. All 40 matched in the clean comparison. No training was run.

**What to check.** Review the whole recording after a drop warning. Removing only the last command can leave earlier errors in place. We found no matching timing pattern at 6,681 public recording boundaries. Metadata alone cannot establish the frequency of this failure.

[Interactive example](https://rumirobotics.com/video-boundary/) · [Reproducer and earlier reports](experiments/video_boundary/) · [Compare two readers](experiments/video_boundary/#follow-up-on-current-source)

## A still sensor appeared to vary

Rounding can give identical readings a positive standard deviation. Across three public collections, 15 of 51 constant sensor and command channels had positive saved spreads. The LeRobot source revision we tested produced one such result. The proposed calculation in [PR 4704](https://github.com/huggingface/lerobot/pull/4704) produced none.

**What to check.** If the recorded minimum and maximum match, recalculate the spread at higher precision before interpreting it as movement. This helps explain [an existing report](https://github.com/huggingface/lerobot/issues/5289). The study leaves the impact on physical performance open.

[Statistics check](experiments/action_replay/#follow-up-on-current-source) · [Try Input Lab](https://rumirobotics.com/input-lab/) · [Explore the separate hypothetical offset test](https://rumirobotics.com/replay/)

[Search the research library](https://rumirobotics.com/library/) · [Share a reproducible issue](https://github.com/H-Brian/nightbench/issues/new)
