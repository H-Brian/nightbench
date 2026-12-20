# What if one camera shows the next picture?

Advancing the top view by one frame changed the predicted arm commands in all ten examples. **Every change was smaller than the change from one fresh random draw with both views aligned.** The arm predictions moved closer to the recorded commands five times and farther away five times.

| Average across ten windows | Aligned | Top one frame ahead | Aligned, fresh draw |
|---|---:|---:|---:|
| Arm command shift from aligned plan | 0 | 0.0138 | 0.0508 |
| Arm error against recorded commands | 0.0971 | 0.0942 | 0.1022 |
| Gripper command shift from aligned plan | 0 | 0.0069 | 0.0251 |
| Gripper error against recorded commands | 0.0406 | 0.0376 | 0.0329 |

The small average improvement in arm error reverses if we leave out the largest difference, episode 37 at frame 216. Gripper error fell seven times and rose three times. **A lower error cannot verify camera timing.** Check timestamps and the recorder log before acting on [a warning about a missing picture](../preflight_comparison/).

## What changed?

A lost image can leave later commands paired with the *next* picture in one video. We tested that specific mismatch by giving [one SO-101 SmolVLA model](https://huggingface.co/aakashv100/smolvla_so101_pick_place_random/tree/544904b6dcea2dde3fc1a091237c1fd786f30e78) a top view one frame ahead, about 33 ms at 30 Hz. We kept the gripper view, joint readings, instruction, target commands and random numbers fixed. We introduced this mismatch deliberately. We have no evidence a frame was lost in [these recordings](https://huggingface.co/datasets/aakashv100/so101-pick-place-random-trimmed/tree/2163b8ff6999d41556dcfcad28c3954e9f421bf6).

We ran 20 offline predictions, two at each of ten moments drawn from the publisher's five validation episodes. Both aligned error scores exactly matched [the previous replay](evidence/recorded.jsonl) for every window. The model starts each prediction with random noise. The last column reuses one extra prediction per window from that earlier replay with fresh noise. One draw cannot establish a range of normal variation.

Each score averages absolute differences over 50 predicted commands and either five arm joints or the gripper. We divided by each joint's saved standard deviation. Shift compares two predictions. Error compares a prediction with recorded commands. Neither gives degrees or pickup success. Two windows per episode are related. We tested one offset on one camera. There was no training, simulation or hardware test.

## Check the result

From this directory, run `python -m unittest test_lag` and `python lag_summary.py` to check [the saved numbers](evidence/lag.jsonl) with Python alone. To run new inference, follow [the recorded replay setup](README.md#replaying-the-second-model) with [pinned files](recorded_sources.json), then run the commands below.

```sh
python lag.py cache/recorded cache/base my_run/lag.jsonl
python lag_summary.py my_run/lag.jsonl
```

The run stops on any difference in the two aligned error scores. CPU or library differences can trigger this check. To compare against a fresh local baseline, run the full recorded replay first and pass `--saved my_run/recorded.jsonl` to both commands.
