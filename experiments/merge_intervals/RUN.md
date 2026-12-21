# How to check this study

## Saved evidence

Run these commands from the extracted folder. Python 3.12 suffices for the first check. The second requires PyAV and PyArrow.

```sh
python -B verify.py
python -B test_intervals.py
```

The first command recounts saved outputs and checks internal consistency. It does not repeat the experiments. The second runs eight unit tests on the timestamp matcher and range formatting. To run just the read-only prototype, install av==15.1.0 and pyarrow==22.0.0 and use `python review.py DIRECTORY`. It expects complete local single-track MP4s, conventional LeRobot v3 metadata, ordered rows and trusted inputs. It does no network lookup. It does not perform a decoder sweep or automatic repair.

## Reproduce with local CPU

[The baseline](https://github.com/H-Brian/nightbench/tree/6631f15eed13013cf7146ba4ce32e1ac1a5271ac/experiments/inspect_comparison) pins the tool dependencies, including lerobot-doctor 0.2.0 and the lint source. Use a new Python 3.12 environment on Linux with the FFmpeg 7.1 shared libraries and command line, including libx264. See environment.json for the versions used. Set aside several GB of scratch space. The public download scripts validate file hashes. Review pinned source before execution. If an archive has changed, check it independently before using it. Do not disable assertions.

```sh
git clone https://github.com/H-Brian/nightbench.git nightbench-code
git -C nightbench-code checkout --detach 6631f15eed13013cf7146ba4ce32e1ac1a5271ac
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r nightbench-code/experiments/inspect_comparison/requirements.txt PyYAML==6.0.3 -e ./nightbench-code
python fetch_sources.py up
python fetch_sources.py up --verify-only
work="$(mktemp -d)/inputs"
python public.py "$work"
bash reproduce.sh "$work"
```

The shell driver collects the component runs in dependency order. Separate subprocesses load each source snapshot. The study used an existing CPU environment, cached archives, cached public media and verified local source trees. Some components ran concurrently. We exercised the individual experiments, verified the source snapshots, checked the shell syntax and repeated a synthetic reader comparison after cleanup. We have not exercised a clean network installation or the whole wrapper end to end. Versions, grouping, available codecs and builds can affect exact outcomes. The wrapper reconstructs the earlier eraser outputs for the optional coverage comparison. The present study used the existing files for that comparison. No original videos, model weights, source archives or recorded action arrays are in this bundle.

## Evidence map

All data files below are JSON in the data folder. Ranges are inclusive, row IDs are zero-based and camera names are the keys in the source.

* **merge.py, build.py** create input sessions, trim with delete_episodes, and run merge_datasets. The release, main, base5461, base5579, fix5461 and fix5579 reports contain per-operation results and source digests. The recorded cases use the same two inputs across versions. The new cases redo the synthetic trim on each snapshot. The names s8 and s16 belong only to the older eraser study.
* **probe.py, numbered.py** read all synthetic rows on each backend, verifying action IDs, linear frame markers, returned pictures and single-view retries after exceptions. The high bit 32,768 identifies the wrist. The per-snapshot reports ending in pyav or torchcodec include every synthetic marker. No marker is used in the timing screen.
* **real.py** saves public-pyav and public-torchcodec for sequential RGB checks on the original. public-joined compares decoded RGB hashes in memory against immediate inputs. An alternate match requires a unique source hit in that camera. Fixed samples combine edges, the join, every 40th command and four additional indices. Exact tested indices are saved. **confirm.py** verifies source tensors and the wrong pair directly. **verify_views.py** separately queries each camera and checks order reversal. **subset.py** compares filtered versus original indices.
* **isolate.py** makes just the top clock match before the join, then exercises both readers in each order. It also tests nine separate public trims. **intervals.py, screens.py, checks.py** supply timing results and stock tool comparisons. The fps baseline warns for a difference exceeding 0.1. **competitors.py** compares pinned independent tools with isolated Python imports. DataDoctor full mode and the similarly named stock doctor are separate implementations here. No timing notice is counted as proof of incorrect pixels.
* **controls.py, reorder.py, window.py** generate counterexamples and compare the bounded repeat check with stock Inspect on the same sample. The experimental prototype keeps the stock episode-length check and skips non-unique or conflicting query times. It validates actual decoded times with a 100-microsecond limit and retains the rate discrepancy in its report. Its full header scan adds work. It does not implement camera-order analysis. archived-windows contains only new checks of existing files, reconstructed by setup_cases.py in the wrapper.
* **hole.py, loss.py, challenge.py, score.py** exercise missing compressed packets. The trial at index 12 informed the two expanded review rules. loss covers the remaining 21 interior positions at a four-picture interval. challenge covers 22 interior positions at an eight-picture interval. Each case starts from the clean fixture. The score counts a decoder exception or a marker that is different or unclear. An unclear marker is a request for review. This experiment does not inject a camera stall during real acquisition. It removes compressed packets while preserving the other timestamps.
* **sources.json, pins.json, input.json, recording.json** identify upstream code, two competitor snapshots and the two public inputs. The script checks module hashes for each source overlay and uses the installed release for the reader. The upstream snapshots do not represent approved releases. The comparisons are regressions on known issues and deliberately manufactured cases. There was no physical test or deployment.
