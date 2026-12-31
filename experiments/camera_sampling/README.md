# Could the wrist and fixed cameras be swapped?

A vision-language-action model uses words and pictures to propose robot commands. A clear picture can still arrive in the wrong input. Before retraining, check that each video shows the view its name promises.

This experiment offers a **read-only hint** for a moving wrist camera paired with a stationary camera. It assumes more of the picture changes on the wrist. On 102 recorded pairs, three sampling schedules agreed 97 times and disagreed five times. All 97 decisions matched the study references. **Fifty pairs came from one known setup error.** These counts say little about a new installation.

[Explore the camera study](https://rumirobotics.com/camera-views/) · [Recount the evidence](recount.py) · [Source manifest](sources.json)

## Try two clips

Run from this folder with Python 3.12. Supply one synchronized demonstration per clip, presumed wrist first. Use constant-rate MP4 files with matching rates and lengths, a single video track, and at least ten frames. Cut out the demonstration first if a file holds multiple recordings.

```sh
python -m pip install numpy==2.2.6 av==16.1.0
python inspect_pair.py presumed-wrist.mp4 fixed.mp4
```

- **Possible reversal** means the second view changed more under all three schedules. Check the labels visually before changing anything.
- **Motion agrees** means the first view changed more each time.
- **Uncertain** means a tie or disagreement. Inspect both clips manually.

The script reads local files and prints its scores. It never relabels a stream. A stationary wrist, changing light, someone crossing the fixed view, or misaligned clips can fool it. Matching frame counts cannot guarantee synchronization. This study used no model, commands, or hardware trials. It cannot measure the effect on a robot's success.

## What changed when we sampled at different times?

Counts show matches to the reference at **192 pixel locations per image**, with each recording counted once per row.

| Frames per view | Eraser | SO-101 lift | B601 |
|---|---:|---:|---:|
| 2 | 15/20 | 32/32 | 50/50 |
| 3 | 20/20 | 32/32 | 50/50 |
| **5, primary test** | **19/20** | **32/32** | **50/50** |
| 9 | 16/20 | 32/32 | 50/50 |
| Require 3, 5, and 9 to agree | 15 correct, 5 uncertain | 32/32 | 50/50 |

We chose the five-frame test after exploring eraser clips and before scoring lift. It flagged all 76 reversed pairs, including 26 deliberate swaps. It also flagged one of 26 pairs left in the documented order, eraser episode 9. Using every pixel gave the same five-frame decisions. The perfect three-frame result is exploratory. We chose the agreement rule for the local tool after seeing eraser and lift, before scoring B601. All five deferrals came from eraser.

**A short glimpse can mislead.** On lift, two frames seven frames apart gave the wrong answer in 32 of 32 clips when starting 5% of the way through. Moving the same comparison to 35% gave the right answer in 32 of 32. These are repeated measurements of the same recordings.

For each schedule, sample evenly from 10% through 90% of the video. At the centers of a 16 × 12 grid, average the absolute changes in red, green, and blue between consecutive samples. Compare the median of those averages across views. The local tool reuses nine images per view for all three schedules. It still decodes both clips fully.

## Where the answers came from

- [Eraser](https://huggingface.co/datasets/makermods/eraser_place_unblurry_real/tree/325b5699c85050a970aac4756da7689b098299a2) supplied 20 development clips after setting aside pilot episodes 0, 6, 12, 18, and 24. [SO-101 lift](https://huggingface.co/datasets/LUOSYrrrrr/so101_pick_lift_dual_rgb_20260929/tree/0c5516b9bde7a52567960b3007e8fa2544bc9335) supplied all 32 clips. We used publisher labels as the reference and deliberately reversed half the pairs in each collection with seed 8129.
- The [B601 publisher](https://huggingface.co/datasets/manavgoel4/molmo_act2_boxcutter_tray/blob/0b2c9bf13f243039c013e60a8dd4b5e3a9e22836/README.md) reported reversed wrist and top labels. We used the stored order throughout, so this collection has no correctly labeled controls. Both video tracks span 27, 20, and 23 more frames than recorded rows in episodes 17, 35, and 41 respectively. We used the declared video intervals. Excluding those episodes leaves 47/47 five-frame matches. The cause of the extra frames is unknown.

[rdq already checks for swapped cameras](https://huggingface.co/datasets/EPITECH-LILLE/eval_training/discussions/2). Nightbench tested how timing changes the answer and when to defer to a person. The three collections share setups within each task. The study cannot estimate how often swaps occur.

## Reproduce

```sh
python recount.py
python -m unittest -v test_sampling
```

The recount uses only Python's standard library and the three CSV files of derived scores. The tests include two generated video checks when NumPy and PyAV are installed. For a fresh run from the original public recordings, add DuckDB and allow about 407 MB of downloads in separate cache folders.

```sh
python -m pip install duckdb==2.0.1
python reproduce.py eraser cache/eraser --download
python reproduce.py lift cache/lift --download
python reproduce.py box cache/box --download
```

The runner verifies file sizes and SHA-256 digests, reads episode intervals, and compares fresh scores to the CSVs at nine decimal places. Omit `--download` to use only cached files. Decoder differences can affect RGB values. Use `--output fresh.csv` to inspect fresh scores in a new file.
