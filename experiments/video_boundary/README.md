# When the last command gets the next recording’s picture

A robot learning from demonstrations should see the picture that goes with each command. We asked LeRobot 0.7.1 to load only recording A. **The final command in A came back with the first picture from B** after we forced the recorder to lose one image. The recorder warned about the drop. The training batch loaded without an error.

This happened in a controlled CPU experiment. We saw **no matching warning sign in 6,681 public episode boundaries** we could screen. The public check looked at timing metadata. We don't know how often the problem occurs in practice.

[Interactive example](index.html) · [Recorded IDs](audit.json) · [Counts](scores.json) · [Source hashes](sources.json)

## What to check before training

If the recorder reports a dropped image, inspect the whole demonstration. Removing only its last row can leave earlier pictures paired with the wrong commands. A simple first check compares each camera’s video duration with the number of command rows and looks for a neighboring recording in the same file.

Run this local check from the folder containing boundary.py. Only PyArrow is needed.

```sh
python boundary.py /path/to/local/lerobot-v3-dataset
```

It reads info.json and episode metadata. It writes nothing. It assumes a constant frame rate and ordinary row timestamps starting at zero. Exit 0 means no short span detected. Exit 1 requests review. An unreadable or unsupported dataset is an error. Examples are limited to five per reason. The episode count assigns each episode its most concerning reason.

- **neighbor_at_risk** means a camera’s span is at least half a frame short and the last expected lookup falls in the immediately following segment in that camera file. This is the highest priority for review.
- **short_span** means the recorded duration looks short. Inspect the actual file and time convention.
- **check_end_convention** means the metadata may give the last frame’s time as the end. An isolated video with 301 pictures at 30 frames per second can have pictures at both 0 and 10 seconds. Multiplying 10 by 30 would undercount it by one.

The checker uses a 0.01-frame tolerance for adjoining intervals. Overlaps, missing or incorrect metadata, variable frame rates, longer gaps, stale pictures, and camera synchronization need separate checks. A flagged span cannot tell you where an image was lost. Never automatically delete examples based on these flags.

## What we measured

We created two 40-row synthetic recordings with one camera. Each command label and corresponding picture carried the same number. A used 0–39, B used 100–139. We delayed a video worker after it took the first picture so a real queue timeout would occur. This is an injected stress test. The program submitted frames as fast as possible and assigned 30 Hz timestamps. It did not move hardware, run a simulator, train a model, or measure policy success.

| Test | Queue slots | Incorrect images in the affected 40 rows | Last lookup |
|---|---:|---:|---|
| No loss in A | 5 or 30 | 0 | A’s 39 |
| A lost 6 | 5 | 34 | B’s 100 |
| A lost 31 | 30 | 9 | B’s 100 |
| A lost 39 | 38 | 1 | B’s 100 |
| B lost 106, at end of file | 5 | 33 plus one error | Read failed |

When A lost image 6, command 6 received image 7. Each later picture moved forward one position. Command 39 got image 100. All B commands still matched. Rejecting only lookups past A’s endpoint would remove the foreign image and leave 33 wrong pairs. Holding out A would also discard six valid pairs. If only the last image went missing, holding out A would discard 39 valid pairs. These retention comparisons are calculations on saved lookups.

We decoded every MP4 picture in order, checked the stored action IDs and timestamps directly in Parquet, then requested each episode separately using a PyTorch DataLoader. Both PyAV and TorchCodec returned the same picture IDs. When a full batch failed at the physical end of the file, we requested the first 39 and last row separately. The last request raised FrameTimestampError or IndexError respectively. The two readers saw the same files.

The [streaming encoder](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/video_utils.py#L890) timestamps surviving pictures consecutively. The [writer](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_writer.py#L525-L589) can append B after A’s actual video duration while retaining every action row. The [reader](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_reader.py#L428-L447) adds the episode start time to the requested time. The last nominal timestamp of A can then point exactly to B’s first picture. The optional streaming path was explicitly enabled. The 30-slot case used the usual buffer capacity. The stall was deliberate in every loss case.

## Public metadata check · December 20, 2026

We looked at the first 30 Hugging Face dataset search hits for each of “so101” and “so100” by downloads, then added a second sample sorted by latest modification because only 14 of the original 60 qualified. Of 120 hits, three were gated, 28 had another format, 14 lacked the requested public file, 14 had incomplete coverage in the first metadata shard, and one had no video. We screened 60 datasets from 14 publishing accounts, including simulated examples. One account supplied 20 of the 46 recently updated collections. The sample is highly clustered.

The 60 datasets declared 18,821 episodes. In 57 datasets, 6,681 episodes had an adjacent next segment in the same file for at least one camera. None combined that adjacency with the shortfall that triggered the synthetic result. We did not check the actual pixels at those boundaries or establish how these datasets were recorded.

A duration test alone flagged all 10,990 episodes in [one collection](https://huggingface.co/datasets/gpudad/so101_pick_cube_chunked/tree/e123f74b755f16f54bdb9d629cbc7cc2dc9426b0). Its index ranges and timestamps are consistent with inclusive endpoints and individual files. We decoded all three views of episode zero. All three contained the expected 301 pictures. This spot check refutes a missing-frame diagnosis for those counts. It does not certify the other episodes. [Aggregate evidence and video digests](field.json).

## Prior work and scope

[lerobot-doctor](https://pypi.org/project/lerobot-doctor/0.2.0/) checks file counts and much more. [Seeed’s guide](https://wiki.seeedstudio.com/robotics/hands_on_dataset_quality/) covers dataset checks for builders. [LeRobot issue 3883](https://github.com/huggingface/lerobot/issues/3883) describes a different problem at merged file boundaries. [Research on temporal misalignment](https://proceedings.mlr.press/v267/huey25a.html) studies learning from demonstrations with different timing. Here we test the exact picture IDs that a filtered batch returns after a known recording loss. This experiment cannot establish training or evaluation leakage in any public dataset.

## Reproduce the controlled test

Run from this directory. The offline checks use only standard Python and recount saved results.

```sh
python -m unittest test_boundary
python recount.py
```

Fresh recording and reading use Python 3.12 on Linux x86-64, a CPU, FFmpeg shared libraries compatible with TorchCodec 0.7.0 and the [0.7.1 PyPI wheel](https://pypi.org/project/lerobot/0.7.1/). Use a fresh environment. The program verifies the selected LeRobot source digests, writes synthetic files into a temporary folder, and checks the precise missing IDs. Unexpected extra losses on an overloaded host fail the test. Keep Python assertions enabled.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1 python reproduce.py fresh.json
cmp audit.json fresh.json
```

The interactive example is a static replay of measured IDs. Rebuild it with python render.py. Optional check_ui.py uses Playwright and Chromium. The public sample is reported as aggregates, separately from the runnable synthetic test.


## Follow-up on current source

December 20, 2026. Dropped-frame desynchronization was already recognized in [PR 4462](https://github.com/huggingface/lerobot/pull/4462), which supports blocking the producer in offline conversion. [PR 4699](https://github.com/huggingface/lerobot/pull/4699) proposed filling gaps with the previous picture on a feature branch. [PR 4533](https://github.com/huggingface/lerobot/pull/4533) addresses the PNG staging path. The reader consistency report [#4976](https://github.com/huggingface/lerobot/issues/4976) and [PR 4989](https://github.com/huggingface/lerobot/pull/4989) are particularly related.

We reran five cases using [current main at 7b8becc](https://github.com/huggingface/lerobot/tree/7b8becc3678ce997f3ed942d2f46db538642b266) and the previously tested CPU dependencies. Both video readers matched the saved outcomes. The 30-slot loss case returned B’s picture 100 for A’s final command, with nine incorrect pairs. The clean case returned A’s picture 39 with no incorrect pairs. No episode metadata was edited.

We also ran the exact proposed reader validation method from [PR 4989 at e1535ae](https://github.com/huggingface/lerobot/pull/4989) against the loaded readers. It accepted all five cases, including the corrupted ones. A 40-row episode at 30 Hz occupies the recorded interval [0, 39/30) after losing one image. Its final nominal timestamp equals 39/30, the next recording’s start. The candidate tests a strict greater-than comparison with tolerance, so equality passes. A neighboring interval in the same video file disambiguates the exclusive endpoint. Merely rejecting the boundary lookup would still leave the earlier shifted pairs. A duration-only rule needs caution for standalone files with inclusive timestamps.

This executes the proposed validation method in isolation on real datasets created by main, without installing all changes from the PR. It is a regression case for the current proposal and does not imply the proposal causes the original corruption.

After setting up the reproduction environment above, check out the pinned main source separately and run from this folder:

```sh
PYTHONPATH=/path/to/pinned-lerobot/src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1 \
  python review_reader_pr.py fresh-reader-results.json
cmp reader_pr_results.json fresh-reader-results.json
```

The script verifies the current file hashes and retrieves the pinned proposed method (or accepts a verified local copy via --reader-pr). [Measured results](reader_pr_results.json) · [Source review](review_reader_pr.py).
