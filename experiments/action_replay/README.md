# Nightbench Replay

**Exactly constant inputs can have a positive saved standard deviation because of arithmetic rounding.** In a pinned public can-placement collection, two recorded sensor channels stayed constant across 102,778 rows. We recreated the published mean and spread, and the historical LeRobot 0.6.1 functions reproduced all 9,600 episode-level means and standard deviations. The result helps explain the input-scaling problem discussed in [issue 5289](https://github.com/huggingface/lerobot/issues/5289). The existing [PR 4704](https://github.com/huggingface/lerobot/pull/4704) addresses numerical precision.

On three pinned public robot datasets, 51 sensor and command channels stayed exactly constant. The published statistics assigned positive spread to 15 of those channels. Current LeRobot source gave one of the 51 a positive spread when we recomputed the statistics; the proposed fix in PR 4704 gave all 51 zero spread. Correcting a statistic does not establish a safe input scale or improve a trained policy. [See our follow-up](#follow-up-on-current-source).

Below, Replay explores the separate question of what a trained model predicts when one reading is deliberately changed. The larger hypothetical perturbation is exploratory.

[Explore Replay online](https://rumirobotics.netlify.app/replay/) or download [the self-contained report](Nightbench-Replay.html) and open it in a browser. The file runs locally and makes no network requests. Choose a reading, compare the two sizes, then inspect each recording. The CSV export contains the measurements behind the charts.

## Why a fixed reading can have a positive spread

The model subtracts an average from each reading, then divides by the saved spread plus a tiny constant. The left wrist roll had a saved spread near 0.00110 despite its constant value. An offset of about 0.088 becomes a shift of about 80 units inside the model. On the moving right wrist roll, the same offset becomes about 0.00144 units. This comparison includes the effect of scaling. It cannot say which wrist the neural network intrinsically relies on more.

We traced a numerical explanation. In single precision, calculating the average of squares minus the square of the average can introduce error. Even the average of identical readings can depend on how many are added. We repeated this calculation within each recording, then combined the results by frame count. The means and spreads matched the can dataset and packaged settings in 32-bit precision. As an independent check we ran the numerical functions from LeRobot 0.6.1 on these rows. All 9,600 episode-level means and standard deviations matched the stored summaries for 200 recordings, 12 state channels, and 12 command channels. A direct, centered calculation in 64-bit precision gave zero spread for both fixed joint readings. The left wrist flex spread was 0.0189 in the rows versus 0.198 in the file. Replacing the tiny spread with zero during prediction could amplify a new offset even more.

We also checked four other targeted releases. Three are related cup collections. These examples cannot estimate frequency across robotics datasets.

| Release | Rows | Fixed sensor channels with a positive saved spread | Recreated means and spreads for sensors and commands |
| --- | ---: | ---: | --- |
| [Can placement](https://huggingface.co/datasets/notstrober/can-drink-to-cupholder-right-arm-bimanual2) | 102,778 | 2 | Yes |
| [Left cup](https://huggingface.co/datasets/xlerobot-team/xlerobot-left-pick-cup-sep3-20260903-2015) | 6,507 | 2 | Yes |
| [Right cup](https://huggingface.co/datasets/xlerobot-team/xlerobot-right-pick-cup-sep2-trim-20260906) | 13,307 | 2 | Yes |
| [Merged cup](https://huggingface.co/datasets/xlerobot-team/xlerobot-pick-cup-lr-merge-20260904) | 60,464 | 0 | Yes |
| [Toaster](https://huggingface.co/datasets/sameer-s1/bread-in-toaster-dataset-v1) | 32,670 | 0 | No |

A match means exact equality of all means and standard deviations after casting to float32. A different computation, grouping, or numerical library may yield a different result. The toaster release illustrates that limit. We do not know which historical code produced each file.

**Separate question.** [Which recordings were used to scale inputs?](scope/) Four toaster ACT releases name subsets of 2, 8, 29, and 58 episodes. Their identical saved normalizer files match the 64-episode metadata. The distinction matters for someone with only two recordings trying to reproduce the result. We have no evidence that extra training targets were used or that performance changed. The check compares the files to their declared scope independently of the numerical reconstruction above.

## What we changed

A two-arm robot puts a can into a cup holder with its right arm. We used a published model trained to imitate demonstrations. This kind of model, called ACT, sees three camera views and the joint readings together and predicts a sequence of 100 commands. We changed one number in the readings and asked the same model for a new plan. The three images and all other readings stayed the same.

The parked left wrist roll had exactly one value across 102,778 rows. We tried two offsets, both in the original recording units. The larger offset is the distance between the two values seen on a **different** sensor, left wrist flex. We have no evidence either offset occurs on the fixed wrist roll. For comparison we also swapped the flex reading between its two observed values and tried the same offsets on the moving right wrist roll.

| Reading changed | Offset | Next move change | Plan change | Next move error |
| --- | ---: | ---: | ---: | ---: |
| Original | None | 0 | 0 | 0.04214 |
| Unchanged repeat | None | 0 | 0 | 0.04214 |
| Left wrist flex | Swap observed values | 0.002147 | 0.001417 | 0.04266 |
| Left wrist roll | ±0.001 | 0.004963 | 0.003314 | 0.04224 |
| Left wrist roll | ±0.08791 | 0.4948 | 0.398 | 0.4874 |
| Left elbow | ±0.001 | 0.003495 | 0.001828 | 0.04214 |
| Left elbow | ±0.08791 | 0.1166 | 0.05925 | 0.1195 |
| Right wrist roll | ±0.001 | 5.967e-07 | 3.557e-07 | 0.04214 |
| Right wrist roll | ±0.08791 | 4.725e-05 | 2.648e-05 | 0.04214 |

**How to read the table.** The first two change columns compare predictions with and without the adjustment. The last column instead compares the next prediction with the operator’s recorded command. Smaller numbers in that column mean a closer match. We divide by each channel’s saved standard deviation so a command with a wide range doesn’t dominate the average. These units have no direct conversion to pickup success or physical distance.

**Practical takeaway.** Check whether a fixed input represents a live sensor, a disabled component, or padding. Check its values across restarts with the robot stationary before choosing a realistic offset for offline testing. A constant value that never changes cannot cause this effect. Do not treat the borrowed step as a hardware specification, change a trained model’s scaling blindly, or send these test commands to a motor.

## Related work

- [LeRobot issue 5289](https://github.com/huggingface/lerobot/issues/5289) describes a parked-arm problem. [LeRobot Doctor](https://github.com/jashshah999/lerobot-doctor) checks for zero spread. [Input Lab](https://rumirobotics.netlify.app/input-lab/) estimates the amplification for an input.
- [Toward Observability in Physical AI](https://github.com/sameershah21/physical-ai-observability) probes joint and camera influence. [WorldFlux](https://worldflux.ai/guides/open-weight-vla-action-space-safety-stress-benchmark) tests visual changes. This replay links one named input to individual commands for the opposite arm while holding the images fixed.
- [Sapien1](https://sapien1.com/research/lerobot-split-normalization) investigates the effect of selecting training episodes. [LeRobot PR 5596](https://github.com/huggingface/lerobot/pull/5596) proposes an option for fitting statistics on training episodes with an evaluation split. Our scope tool looks back at published model files and compares them with raw rows.
- [LeRobot statistics code](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/datasets/compute_stats.py) provides the episode calculation and weighted combination that inspired the numerical check.

## Scope and checks

We used the [notstrober model](https://huggingface.co/notstrober/can-drink-to-cupholder-right-arm-bimanual2-act-r34-240k/tree/1295e1fad17cff7e8c8188019d569f5060500cc6) with its [named collection](https://huggingface.co/datasets/notstrober/can-drink-to-cupholder-right-arm-bimanual2/tree/6a2d48ac2854a95cc02ea2043fe3a7688c83bbde). Both list Apache-2.0. The training configuration leaves the dataset revision and episode list unspecified. We pinned the releases used here. This is one model, one task, and a convenience sample of 16 of 200 recordings from the source collection. There is no independent holdout. The replay never shows the model what happens after a predicted movement. We did not train a new policy, run a physics simulation, or move hardware.

- [Protocol](protocol.md) · [CSV](replay.csv) · [Summary](summary.json) · [Source hashes](sources.json) · [Precision checks](precision_summary.json)
- The primary measure averages absolute changes across six right-arm outputs in the first command. Plan change averages six outputs over 100 steps. Each episode contributes three scenes at 20%, 50%, and 75% of its length. We average both signs and all three scenes within a recording before taking the median of the 16 averages. The 720 predictions are 48 matched scenes with 15 variants each. These are correlated observations.
- Each scene uses an unmodified input, an identical repeat, one flex swap, and 12 signed perturbations. For offsets, the CSV index is 2 for left elbow, 4 for left wrist roll, and 10 for right wrist roll. The swap uses 3. The first six outputs belong to the left arm. Columns joint_6_change through joint_11_change cover the right arm.
- The repeated baseline checks consistency inside one batch. We compute each shared camera’s features once per batch and skip discarded attention maps. At the first scene we compared two predictions against separate stock single-example forwards, including one changed wrist. Maximum absolute difference was 0.00000144 or less. Changes near that scale deserve caution. Individual medians and the median of paired differences answer different questions.

## Run locally

Use Python 3.12 from this directory. Use an empty cache outside your checkout. The two quick checks need no videos, weights, GPU, or hardware.

```sh
python -m pip install numpy==2.2.6 duckdb==2.0.1 safetensors==0.8.0
python reproduce_precision.py ../precision-cache
python precision.py ../precision-cache/can --details
python scope/reproduce_scope.py --cache ../scope-cache
python -m unittest discover -s . -p test_replay.py
python -m unittest discover -s scope -p test_scope.py
python summarize.py
```

The precision check verifies about 10 MB of inputs. For your own data, point precision.py at a complete local LeRobot collection with float32 state and action vectors, named channels, contiguous episode and frame indices, and metadata. It loads the numeric rows into memory. The [scope tool](scope/) also needs the trained model’s configuration and saved processor.

For an actual new forward pass, install the following packages in the same environment. The first command selects the CPU builds for Linux. Fetching the model, row data, and first video file of each camera requires about 879 MB. No account or token is required for these public inputs. The replay is specific to this model, schema, camera layout, and task.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install lerobot==0.6.1 av==16.1.0 einops==0.8.2 draccus==0.11.6 huggingface-hub==1.33.0
python fetch.py ../can-cache
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python replay.py ../can-cache ../my-replay.csv
python summarize.py ../my-replay.csv
```

The fetch and reproduction commands also accept `--offline` for a previously verified cache. Replay rechecks the input files before inference. Use `python summarize.py ../my-replay.csv --embed my-copy.html` with a copy of the report to refresh it. A recount of the saved CSV verifies the summary only. The Python replay command runs the model.

The saved run used CPU PyTorch 2.8.0, torchvision 0.23.0, LeRobot 0.6.1, PyAV 16.1.0, DuckDB 2.0.1, NumPy 2.3.5, and Hugging Face Hub 2.8.0. The latter two were outside LeRobot’s declared version ranges. The installation commands use compatible versions. We rechecked all 15 variants of the first scene under NumPy 2.2.6 and Hub 1.33.0. Every measured output difference agreed within 0.00000144. Video decoding and numerical kernels can vary across machines.

The source kit contains derived measurements and analysis code. It excludes model weights, images, and upstream datasets. This is an experimental Rumi Robotics study within Nightbench.


## Follow-up on current source

December 20, 2026. We repeated the historical five-release check using NumPy 2.2.6 and DuckDB 2.0.1 (four matches, one non-match). We separately examined the current source at [7b8becc](https://github.com/huggingface/lerobot/tree/7b8becc3678ce997f3ed942d2f46db538642b266) and the proposed statistics fix [PR 4704 at 8b9f135](https://github.com/huggingface/lerobot/pull/4704). The latter already covers synthetic constant-channel cases. Our contribution is a check on actual published numeric rows.

| Sample | Exactly constant sensor / command channels | Positive saved spreads |
| --- | ---: | ---: |
| Can placement (102,778 rows) | 2 / 5 | 2 / 5 |
| Left cup (6,507 rows) | 11 / 11 | 2 / 2 |
| Right cup (13,307 rows) | 11 / 11 | 2 / 2 |
| Total | 24 / 27 | 6 / 9 |

We imported the statistics functions and their dependencies within the pinned source files, calculated per-episode statistics, and aggregated them. Current main produced one positive constant-channel spread (about 5.25e-6), and the proposed fix produced zero for all 51. Historical saved spreads are not estimates of present-day hardware drift. This calculation did not exercise the full patched library, retrain a model, or validate a normalization floor. Even exact zero spread can amplify unexpected readings when divided by a tiny epsilon.

```sh
python -m pip install numpy==2.2.6 duckdb==2.0.1
python review_precision_pr.py ../precision-cache fresh-pr-results.json
cmp precision_pr_results.json fresh-pr-results.json
```

[Derived results](precision_pr_results.json) · [Pinned source review](review_precision_pr.py)
