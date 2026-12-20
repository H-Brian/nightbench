# Nightbench tools

**Before training on one dataset**, [run Preflight](PREFLIGHT.md) with `nightbench preflight ./my-dataset --video`. It checks recording times, saved sensor statistics and a sample of pictures. [Try a numbered recording](https://rumirobotics.com/preflight/) without installing anything.

**Check a LeRobot split before publishing a benchmark, or audit a training mixture before merging datasets.** Nightbench shows which clips share frames, which movements you would sample twice and whether the same motion has different labels. It runs locally on a CPU and leaves the recordings untouched.

[Nightbench](README.md) · [Try Mix in your browser](https://h-brian-nightbench.static.hf.space/#mix) · [Run locally](#try-it-with-three-synthetic-clips) · [New to robot training?](TRAINING.md)

## Can you trust the split?

One recording can become several short demonstrations, or *episodes*. If you train on one and test on its neighbor, the test may reuse movements or even frames the model has already seen.

- **Overlapping cuts.** On [600 sorting clips](#what-the-checker-misses), video references alone found 550 overlapping pairs. A separate pass using just joint readings and commands found the same pairs. Either method reproduced all 50 known recordings. The publisher kept validation separate.
- **Hidden repeats.** On [300 mug clips](examples/CONTINUITY.md#the-mug-recordings), both default checks returned zero. Ignoring 50 verified copies of the final row per clip and lowering the minimum match from nine to five frames exposed 50 exact overlaps. The source map confirmed all 50.
- **Adjacent cuts.** The experimental [continuity check](examples/CONTINUITY.md) flagged 106 of 131 clean joins on the mug data. It missed every gap and failed to reconstruct any complete six-clip recording. Use it to inspect candidates. Keep trusted recording IDs for splitting.

## What changes when you merge datasets?

[Mix](MIX.md) takes training and evaluation sources separately. It lists every copy, estimates sampling shares and flags differences in instructions, rewards and success labels where available.

- Two [cube-to-bowl releases](MIX.md#try-the-real-examples) contain 800 entries but only 551 distinct movements. The 249 shared movements get **62.25% of draws** under uniform episode sampling, compared with **45.19%** if each distinct movement gets one entry.
- Across three [PushT releases](MIX.md#compare-public-hugging-face-datasets-directly), 618 entries represent 206 distinct movements. Every group has a reward difference. Check what the labels mean before discarding a copy.

**How often did we see it?** A [filtered public sample](examples/SURVEY.md) found no shared camera intervals within 48 datasets. Only the known cube-to-bowl pair shared whole motions among 325 dataset pairs. In a [matched test on the mug clips](examples/MUG_ERROR.md), neither of two simple models consistently predicted commands better after seeing other clips from the same recording. These results support checking a specific split or mixture. They give little evidence for widespread accidental leakage.

## Which tool should I use?

| Your question | Start here | What it checks |
|---|---|---|
| Which recordings should I inspect first? | [Preflight](PREFLIGHT.md) | Checks timing, constant readings, repeated movements and optional video, model and split inputs. |
| Did I cut one recording into overlapping clips? | [Split checker](#check-a-split) | Looks for shared video intervals or an exact sequence of movements at clip edges. |
| Could these clips be neighbors even without shared frames? | [Continuity experiment](examples/CONTINUITY.md) | Lists possible joins for manual review. It cannot create a split or trigger an overlap failure. |
| What will another dataset add? | [Mix](MIX.md) | Compares the robot’s positions and commands from start to finish. Shows which whole episodes repeat and how often they would be sampled. |
| Is my test set already in another collection? | [Mix with a test set](MIX.md#start-with-local-files) | Lists test episodes whose complete motion also appears in training. |

You can try a browser example without installing anything. For private files or larger collections, the steps below run on your computer. You do not need a robot or a graphics card.

## Try it with three synthetic clips

Use Python 3.10 or newer. If you already have a checkout, start with the install command inside the repository.

```sh
git clone https://github.com/H-Brian/nightbench.git
cd nightbench
python -m pip install .
nightbench demo
```

Episodes 0 and 1 share ten frames. Episode 0 is in training and episode 1 is in the test, so the report flags episode 1. Episode 2 is unrelated. The JSON report includes these fields.

```json
{
  "overlapping_pairs": 1,
  "groups": [[0, 1], [2]],
  "assessment": {
    "directly_overlapping_pairs": [[0, 1]],
    "evaluation_connected_to_training": [1]
  }
}
```

## Compare datasets with Mix

In the cube example, each of the 249 shared movements appears twice. If you choose randomly from all 800 episodes, those movements account for 498 of 800 choices, or **62.25%**. If each distinct movement counts once, their share drops to **45.19%**.

Try the [pinned verification example](examples/verify_mix.py) from the repository root after installing Nightbench. It downloads about 63 MB of public files, checks the simulation releases and tests two sorting splits.

```sh
python examples/verify_mix.py
```

For your own data, replace the example folders with local dataset roots.

```sh
nightbench mix ./collection-a ./collection-b --format text --csv review.csv
nightbench mix ./training --evaluation ./validation --fail-on-overlap > report.json
```

Mix is an experimental, read-only tool. The same motion can carry different instructions, camera views or rewards. Review the evidence before removing anything. The [Mix guide](MIX.md) covers pinned Hugging Face inputs, CSV review lists, interpretation and limits.

## Check a split

Use this when you know which episodes you plan to train on and which ones you plan to test. Create a text file named `split.json` with the episode numbers from your dataset. In this example, episodes 0 and 2 go into training. Episode 1 is the test.

```json
{"train": [0, 2], "evaluation": [1]}
```

```sh
nightbench check /path/to/dataset --split split.json > report.json
```

Each folder contains files describing the recordings. These descriptions are called **metadata**. The default check needs only `meta/info.json` and the complete `meta/episodes/` directory of a LeRobot v3 dataset. Give it the dataset root. Omit `--split` to inspect the entire collection for possible overlap.

| Method | What it looks for | Inputs |
|---|---|---|
| `--method video` | Shared intervals within the same camera, chunk and video file | Episode metadata and a common frame rate |
| `--method motion` | An exact, nonconstant sequence at the end of one clip and start of another | Complete `data/` Parquet files plus `meta/info.json` |
| `--method both` | The union of those links, with evidence for each method | Both sets of inputs |

For motion matching, frame numbers must start at 0 and increase by 1 without gaps in each episode. The positions and commands must be lists of finite 32-bit floating-point numbers in `observation.state` and `action`. It holds numeric trajectories in memory. The default minimum is nine consecutive rows. Set `--minimum` to change it. The scanner excludes matches that consume an entire clip.

For clips with a documented fixed hold, `--trailing-hold N` ignores N extra copies of the last state and action row in memory for motion matching. Every episode must pass the repeat check or the scan stops. Video intervals are unchanged. Use this only when the dataset construction is known. [See the mug example](examples/CONTINUITY.md#the-mug-recordings).

### Interpret the report

- `same_episode` identifies IDs explicitly listed on both sides.
- `directly_overlapping_pairs` identifies pairs spanning the split. Look up each pair under `links` for the camera and frame range, or the direction and length of the matching motion. Frame ranges include the start and exclude the end.
- `evaluation_connected_to_training` also includes indirect connections. If A overlaps B and B overlaps C, A and C belong to one suggested group. They may share no frames directly.
- `unassigned_count` counts IDs missing from both lists. The scanner forms groups across the whole dataset, including unassigned clips.

For a candidate replacement split, use the following command. The evaluation fraction is approximate. It keeps linked clips together and never changes your dataset. Review task coverage and source IDs before using the proposed lists.

```sh
nightbench check /path/to/dataset --method both --fraction 0.2 --seed 101
```

For an automated check, add `--fail-on-overlap` with `--split`. The command returns 1 when a test episode is connected to training, including direct ID reuse. A completed scan otherwise returns 0. Invalid or incomplete inputs return 2.

## What the checker misses

**Zero matches cannot establish that recordings are independent.** Adjacent cuts, gaps, re-encoding, changed numeric precision and missing provenance can hide shared sources. Repeated scripted motion can also create misleading connections. Prefer trustworthy source IDs when available.

Two development examples illustrate the difference.

| Collection | Clips | Direct pairs by video | Direct pairs by motion | Known source recordings |
|---|---:|---:|---:|---:|
| [SO-101 sorting](https://huggingface.co/datasets/usvz-ccu/so101_sort_600/tree/c745ae5205ca6f4f77c4d3039a6dc937d7316b4e) | 600 | 550 | 550 | 50 |
| [Cube into mug](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1) | 300 | 0 | 0 | 50 |

On sorting, each method recovered all 50 groups in the publisher’s source map. The nine-frame threshold was chosen after inspecting this collection. The publisher kept a complete recording together for validation. The check illustrates a risk when creating a new split. On the mug data, both defaults missed the short overlaps. Even with the [hold adjustment](examples/CONTINUITY.md#the-mug-recordings), the publisher’s map is needed to keep all six clips together.

To reproduce the sorting comparison, run the optional example below. It downloads four pinned public files (about 7 MB) into a temporary directory, verifies their digests and compares the inferred groups to the publisher's map. The sorting check uses temporary files.

```sh
python examples/verify_sorting.py
```

## Related tools

Choose based on the evidence you have. The links point to the implementation or documentation reviewed. Several tools address overlapping problems.

| Tool | Useful for | Where Nightbench fits |
|---|---|---|
| [lerobot-doctor](https://github.com/jashshah999/lerobot-doctor/blob/38681941b6866c6d97d49502ab991c21dfbb9d9b/src/lerobot_doctor/checks/identity.py) | Copied episodes, conflicting labels and declared split conflicts in a dataset | Measure how adding another source changes sampling shares before merging. |
| [Calibra](https://github.com/Calibra-Robotics/Calibra/blob/5e7954be23affb393c96a04fd49072646cf3d422/calibra/leakage.py) | Exact and near-copy validation episodes compared with training | Inspect partial clip overlaps within a dataset or list every occurrence in a proposed mixture. |
| [EpisodeFence](https://github.com/Sakura2589/episode-fence/blob/9f494eba3306fe8599822a7c91b89cb10b62c65c/README.md) | Overlapping observation and action windows using supplied source mappings for sliced clips | Look for shared video intervals or identical motion at clip edges when a separate map is missing. |
| [Retake](https://github.com/TheNandinee/retake/blob/31c9a7ae6cd5811b7ad5a7df3f0825f761b758f0/evidence/HEADLINE.md) | Quality review and a reported scan of 1,754 subsets using [rounded state sequences](https://github.com/TheNandinee/retake/blob/31c9a7ae6cd5811b7ad5a7df3f0825f761b758f0/scripts/13_integrity_scan.py) | Compare complete state and action sequences at float32 precision, with explicit training and evaluation roles. |

## Where to find things

- [Training primer](TRAINING.md) walks through a robot learning to pick up a cube.
- [Mix guide](MIX.md) explains the comparison results, downloads and limits.
- [Examples](examples/) let you repeat the checks on specific public dataset versions.
- [Python source](nightbench/) contains the commands and the matching logic. Start with [cli.py](nightbench/cli.py) to see how each command runs.
- [Tests](tests/) use small artificial datasets to check the results without downloading anything.

## Contributing

For Preflight, [report what you saw](https://github.com/H-Brian/nightbench/issues/new?template=preflight.md). Include the check, the part of the recording it covered and what evidence helped you decide. [Preview the questions](.github/ISSUE_TEMPLATE/preflight.md). A physical trial is optional.

If the checker misses a join or groups unrelated clips, please open an issue with the method, expected grouping and a small synthetic example or a public dataset revision. Please leave private demonstrations and identifying paths out of reports.

Run the tests with `python -m unittest discover -s tests -v`. They use synthetic inputs and work offline.

The code is available under the [MIT license](LICENSE).
