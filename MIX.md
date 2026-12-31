# Nightbench Mix

**How much new motion does another dataset add?** If a smaller collection is already part of a larger one, pooling the two gives the shared demonstrations extra weight. If one collection is your test set, a copy in training can make your score misleading. Mix checks for both before you train.

**How to read a match.** One recorded attempt is an *episode*. Mix compares the position of every joint and every command sent to the robot, step by step. If those two sequences agree from start to finish, Mix groups the episodes together, even if their numbers differ. Check the camera views and instructions before deciding whether to keep both.

For example, a *reward* is a score attached to a step of a task. Two copies of the same movement can have different rewards. A model learning from those scores would receive different guidance depending on which copy you chose.

Mix is experimental and leaves your files untouched. Use [nightbench check](TOOLS.md#check-a-split) for clips that overlap at their edges within a dataset.

## Start with local files

From the repository root, install the CLI and pass dataset folders in the order you plan to add them.

```sh
python -m pip install .
nightbench mix ./v1 ./v2 --format text
nightbench mix ./v1 ./v2 --csv review.csv > report.json
nightbench mix ./v1 ./v2 --evaluation ./held-out --fail-on-overlap --format text
```

All positional folders are training sources. Use one or more `--evaluation` options for separate held-out sources. Supply at least two sources in total, including at least one for training. The command reads the entire contents of each source and uses your roles even if its card describes it as a training split.

Use `--format text` for a short summary. The default is JSON, a structured text report for reading the details or passing them to another program. A CSV is a table you can open in a spreadsheet. Local folders get names like `train_1`, `train_2`, and `evaluation_1` in input order. Keep your own record of the corresponding paths. The optional CSV lists every source and episode ID, frame count, motion fingerprint, number of training and evaluation copies, and a review tag. Choose a fresh filename. Mix refuses to overwrite an existing CSV.

| CSV tag | How to use it |
|---|---|
| `first` | First training occurrence of a motion in input order, then numeric episode order. |
| `repeat` | Another occurrence. Compare camera and annotation differences before choosing a version or weight. |
| `split_overlap` | This motion occurs in training and evaluation. The tag applies to both sides. Keep the whole group on one side when testing unseen motions. |
| `evaluation` or `evaluation_repeat` | Held-out motion absent from training, appearing once or multiple times in evaluation. |
| `excluded_constant` | State or action never changes. Review separately, including single-frame episodes. |

A completed run returns 0. With `--fail-on-overlap` and an evaluation source, any eligible held-out motion found in training returns 1. Errors such as incomplete data return 2. Repetition confined to training never triggers the split check. Check excluded counts even when the command returns 0.

## Try the real examples

```sh
python examples/verify_mix.py
```

This optional example retrieves about 63 MB from five [pinned Hub revisions](examples/mix.json) into a temporary directory. It checks file digests, calls the CLI, and verifies the episode pairs against the publisher's independent identifiers. No video files, API credentials, or GPU are required.

| Input | Result at these revisions | What to review |
|---|---|---|
| Towa25 cube-to-bowl [v1](https://huggingface.co/datasets/Towa25/so101_sim_cube_bowl_newton_paired_high_release_v1/tree/45c9e76549b45487bf51a409d4742cd63c9da314) + [v2](https://huggingface.co/datasets/Towa25/so101_sim_cube_bowl_newton_paired_high_release_v2/tree/be06eb55e30a54af75aa0882706e80e2d3a94471) | 800 entries, 551 distinct motions, 249 shared | v2 adds 151 motions. All 249 pairs agree with the release manifests. |
| Sorting [588 training](https://huggingface.co/datasets/usvz-ccu/so101_sort_588/tree/88c31814eb73a71e929d5a0b860ca67aa99204d3) against [12 validation](https://huggingface.co/datasets/usvz-ccu/so101_sort_val12/tree/9e7aaa17ebca3e747767efd2647e74445685df54) | 0 of 12 match | This is the publisher's intended split. |
| Sorting [600 parent](https://huggingface.co/datasets/usvz-ccu/so101_sort_600/tree/c745ae5205ca6f4f77c4d3039a6dc937d7316b4e) against the same validation set | 12 of 12 match | We deliberately substituted the parent to simulate a configuration error. |

These selected examples show what an overlap looks like. They cannot measure how common accidental leakage is or establish how a publisher trained a model.

### Read the sampling estimates

With the default `--sampling episode`, each training entry has the same probability. Each shared Towa25 motion has two entries, so together they receive 498 of 800 draws in expectation, or **62.25%**. Counting each eligible motion once would give those motions 249 of 551 draws, or **45.19%**.

- `training.repeat_entries` counts extra copies after the first. `repeated_motions` counts distinct groups with at least two training occurrences.
- `repeated_draw_share` includes all copies of each repeated motion in the numerator. Its denominator includes all training entries, even excluded ones. `repeated_share_if_unique` uses one occurrence of every eligible motion and is null if none qualify.
- `--sampling frame` weights each occurrence by its frame count in both calculations. Explicit source weights, task balancing, overlapping windows, and custom loaders can produce different probabilities.
- `sources[].new_episode_ids` gives the first occurrence of each new training motion. A first occurrence can still cross the evaluation split. Always check `matches[].crosses_split` or the CSV before using these IDs. The result is a review list, never an automatic deletion plan.

## Compare public Hugging Face datasets directly

Install the optional Hub client. Use a full commit ID so that the same command refers to the same files later. Local paths and pinned public inputs can be mixed.

```sh
python -m pip install '.[hub]'
nightbench mix \
  hf://datasets/lerobot/pusht@7628202a2180972f291ba1bc6723834921e72c19 \
  hf://datasets/lerobot/pusht_image@1b84c4882e2ab57ccfa3135e4becec6448a32f22 \
  hf://datasets/lerobot/pusht-subtask@184ff45bdafc06900b1dbdca25750e18aefbb0ab \
  --format text
```

The Hub client requests public files anonymously and caches the needed Parquet and metadata files. It skips standalone video files. Parquet files can include embedded images and be large. For private datasets, use local paths. Reports can contain public source IDs, camera field names, and motion fingerprints. Review before sharing.

In these three PushT releases, all 618 entries reduce to 206 recorded motion sequences. The reward sequence differs in every group and the success flag differs in one. To see which source differs, omit `--format text` and inspect `matches[].variants`. For example, `"next.reward": [1, 2, 1]` means the first and third occurrences have the same rewards, while the second differs. The numbers are group-local labels in occurrence order. A null means unavailable. They say nothing about which annotation is correct.

## When does a duplicate matter?

- [Simulated xArm pushes](studies/xarm-push/) · When we copied every demonstration equally, the arm reached its target in 338 of 800 trials, compared with 337 using one copy. We kept the training budget fixed. Repeating only some examples changes how often the model sees them.
- [Recognizing successful attempts on video](studies/xarm-video/) · We scored the same 798 recordings with and without a copy in training. The final-frame classifier led on familiar recordings and the eight-frame classifier led on unseen recordings when we pooled the results. The ranking switched in two of three runs. The [PushT follow-up](evidence/leakage/) kept the same winner.

Both checks use saved outcomes. You can recount them without retraining a model.

```sh
python studies/xarm-push/check_results.py
(cd studies/xarm-video && python compare.py && python check.py)
```

## How matching works

Mix reads `meta/info.json` and the complete `data/` Parquet tree for LeRobot datasets. It orders rows by episode and frame, checks zero-based consecutive frame indices, and validates total episode and frame counts. It hashes the dimensions and little-endian float32 bytes of the entire `observation.state` and `action` arrays in order. Episode numbers can change. The reader needs sufficient memory or temporary disk for DuckDB to sort the selected columns.

Each group keeps every occurrence, including multiple copies in a single source. Differences in frame rate, channel names, declared cameras, available task text, or numeric `next.reward`, `next.success`, and `next.done` fields are reported separately. The tool reads task text from v3 episode metadata or a v2 task mapping when available. Only optional numeric columns present across all data shards in a source can be compared. Missing metadata can hide differences.

**A match establishes numeric identity only.** Check units, coordinate systems, and time bases. Scripted repeats can produce identical arrays. Different camera names may indicate useful additional views. Matching camera names do not establish shared images. The tool cannot detect partial cuts, altered precision, transformed motions, or common recording sessions without shared full trajectories. A zero result cannot establish independence.
