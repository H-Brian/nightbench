# Nightbench

**Find repeated robot demonstrations before training or testing a model.**

A robot arm sorts twelve objects in one recording. You cut it into a dozen demonstrations. Two cuts share frames, and one lands in training while the other lands in evaluation. The model has now seen part of its test. Another way this happens is when a public dataset already contains your validation set under new episode numbers.

Nightbench checks LeRobot data on a CPU. You can use it without a robot, GPU or video player.

| Question | Command |
|---|---|
| Which clips in one dataset share frames? | [`nightbench check`](#check-a-split) compares video intervals and exact motion at clip boundaries. |
| How much new motion does a second dataset add? | [`nightbench mix`](MIX.md) finds repeated whole episodes, estimates sampling weights and flags copies across training and evaluation. |

## Try it with three synthetic clips

From the repository root in a Python 3.10+ environment, run these commands.

```sh
python -m pip install .
nightbench demo
```

The demo creates three temporary clips. Episodes 0 and 1 share ten frames. Episode 0 is in training, episode 1 is in evaluation, and episode 2 is unrelated. Both checks detect the same pair. Look for these fields in the JSON output.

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

Two 400-episode simulation releases contained **551 distinct motions**. The second release added 151, and the shared motions would receive 62.25% of draws with uniform episode sampling. Mix found all 249 shared pairs using joint states and actions alone. The publisher's episode manifests independently confirmed every pair.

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

Create a file named `split.json` with the integer episode IDs in your split. Replace the example IDs with your own.

```json
{"train": [0, 2], "evaluation": [1]}
```

```sh
nightbench check /path/to/dataset --split split.json > report.json
```

The default check needs only `meta/info.json` and the complete `meta/episodes/` directory of a LeRobot v3 dataset. Give it the dataset root. Omit `--split` to inspect the entire collection for possible overlap.

| Method | What it looks for | Inputs |
|---|---|---|
| `--method video` | Shared intervals within the same camera, chunk and video file | Episode metadata and a common frame rate |
| `--method motion` | An exact, nonconstant sequence at the end of one clip and start of another | Complete `data/` Parquet files plus `meta/info.json` |
| `--method both` | The union of those links, with evidence for each method | Both sets of inputs |

Motion matching expects contiguous zero-based frame indices and finite float32 vectors in `observation.state` and `action`. It holds numeric trajectories in memory. The default minimum is nine consecutive rows. Set `--minimum` to change it. The scanner excludes matches that consume an entire clip.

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

On sorting, each method recovered all 50 groups in the publisher’s source map. The nine-frame threshold was chosen after inspecting this collection. The publisher kept a complete recording together for validation. The check illustrates a risk when creating a new split. On the mug data, the publisher's source map is essential because both methods missed those connections.

To reproduce the sorting comparison, run the optional example below. It downloads four pinned public files (about 7 MB) into a temporary directory, verifies their digests and compares the inferred groups to the publisher's map. No recordings or third-party data are included in this repository.

```sh
python examples/verify_sorting.py
```

## Contributing

If the checker misses a join or groups unrelated clips, please open an issue with the method, expected grouping and a small synthetic example or a public dataset revision. Please leave private demonstrations and identifying paths out of reports.

Run the tests with `python -m unittest discover -s tests -v`. They use synthetic inputs and work offline.

The code is available under the [MIT license](LICENSE).
