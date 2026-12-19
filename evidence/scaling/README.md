# Does letting test episodes set the scale change action prediction?

**The test data changed the scale. The error moved in both directions.** In the 50-episode example, using all recordings to set the minimum and maximum made a small neural network’s average prediction error **1.56% higher** on the last ten episodes. Rotate the test set through all five groups and the average change shrinks to **−0.02%**. A result about the preparation of data does not by itself establish a misleadingly good score.

## What was reproduced

[Sapien1](https://sapien1.com/research/lerobot-split-normalization) compared saved statistics with episode summaries on a proposed split of the `svla` data. We independently checked the underlying numeric rows at the same revision. The first 40 episodes contain 9,180 frames and the last ten contain 2,759. The saved minima and maxima cover all 50. The narrowest training range relative to the full range is 0.84276 for state and 0.84198 for action. Both round to the published ratios. The additional model fits below are a new experiment.

All four collections’ stored minima and maxima match the full numeric data within tolerance. Including the last fifth expands at least one input range in every collection and at least one action range in three. The last two columns count a frame once if any of its 12 values falls strictly outside training limits. We added this descriptive count after starting the fits. Channel counts use the tolerance in [DESIGN.md](DESIGN.md).

| Collection | State ranges expanded | Action ranges expanded | Test frames outside | Share |
| --- | ---: | ---: | ---: | ---: |
| svla | 3/6 | 3/6 | 1,097 / 2,759 | 39.76% |
| easy | 4/6 | 3/6 | 210 / 15,346 | 1.37% |
| shape | 3/6 | 3/6 | 158 / 20,188 | 0.78% |
| pickup | 3/6 | 0/6 | 38 / 10,011 | 0.38% |

## Prediction test

Each model gets six measured joint and gripper values and tries to predict the six recorded commands at that instant. Both models learn from precisely the same training frames. In one run, only those frames set the scale. In the other run, the test inputs and target commands also help set that scale. This deliberately introduces a route for test information to enter training. It does not feed test examples to the optimizer.

Mean absolute error (MAE) is the average size of a miss after converting predictions back to the original file units. Each episode and each of five random seeds gets equal weight. Compare columns within a row. A positive percentage means **higher error** with the full collection’s scale. Columns up to “Seeds better” use the last fifth as test. “All” rotates through the five test blocks including the primary block. The z columns repeat the experiment using means and standard deviations.

| Collection | Copy MAE | Linear MAE | Train min–max MAE | Full min–max MAE | Change | Seeds better | All min–max | z last | z all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| svla | 3.0324 | 2.9671 | 2.4385 | 2.4765 | +1.557% | 2/5 | -0.020% | +2.277% | +0.727% |
| easy | 3.0409 | 2.0888 | 1.6685 | 1.6643 | -0.249% | 3/5 | +0.123% | -0.448% | +0.091% |
| shape | 3.4238 | 2.2939 | 1.6116 | 1.6088 | -0.175% | 3/5 | -0.029% | +0.215% | +0.200% |
| pickup | 0.6493 | 0.8187 | 0.8341 | 0.8336 | -0.067% | 3/5 | +0.319% | -0.328% | +0.221% |

On the reference split, two seeds improved and three worsened. The change ranged from −0.027 to +0.162 file units. Different seeds and blocks reuse data, so their spread describes sensitivity and does not support independent-trial confidence claims.

The copy baseline returns the measured state. On pickup it beats the neural networks under either scaling method. Current action prediction can be easy for a model that simply carries the measured position forward. A linear model with an intercept refitted under either scaling convention should give the same unscaled answer because these linear maps can absorb the change of units. Its largest absolute prediction difference across all runs was 1.9e-12. The neural network sees different scaled inputs and can give different weights to individual command errors. It trains for a fixed number of updates. That can change predictions even with identical starts and batches. The test does not isolate which mechanism matters.

## Scope and sources

We ran 200 matched pairs of small neural networks on 650 episodes with 241,717 frames. No complete state-and-action sequence repeated exactly across the four collections. That check does not rule out shared clips or sessions. The sample reflects availability, and two releases share an uploader. All split choices here are our tests. Only the reference split is intended to reproduce the published example.

- **svla** · [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) · 50 episodes · so100_follower
- **easy** · [MSSerg/so101-easy-task-v1](https://huggingface.co/datasets/MSSerg/so101-easy-task-v1/tree/2c9956c0678b8d0a34a4b4659da0dbf49a386708) · 200 episodes · so101
- **shape** · [MSSerg/so101-figure-shape-placement-v1](https://huggingface.co/datasets/MSSerg/so101-figure-shape-placement-v1/tree/b3cee3f76b8e46dcbc3ef6388016db0ae4383537) · 300 episodes · so101
- **pickup** · [yutammy/pickup_100_vision](https://huggingface.co/datasets/yutammy/pickup_100_vision/tree/99d176d04a3ce3e830aa7de7b718d573514a67bf) · 100 episodes · so101_follower

The reference repository name says SO-101 while its metadata says `so100_follower`. The other 600 episodes have SO-101 labels. Hardware identity was not independently verified. See [sources.json](sources.json) for all revisions and 12 file digests. No raw trajectories, videos or trained weights are distributed.

This is an offline regression test, with no vision, task context, past observations, simulation or hardware rollout. It does not execute LeRobot’s training pipeline or a diffusion policy. It cannot diagnose a particular software version or estimate task success. The dated plan uses “classifiers” in its opening line in error. All fitted models predict continuous values.

**Practical implication.** For a test intended to measure generalization to unseen episodes, split first and fit preprocessing on training rows. Record the source of the scales with the split. If deployment uses fixed physical limits known in advance, document those separately. A difference in ranges alone is insufficient reason to discard data.

## Check the numbers

From this folder, run the offline arithmetic checks with Python 3.12 and no external packages.

```sh
python -S verify.py
```

This reconstructs [summary.csv](summary.csv) from 6,500 paired episode errors in [errors.csv](errors.csv) and the 40 fold and scaling checks in [checks.csv](checks.csv). It checks consistency with [ranges.csv](ranges.csv) and [coverage.csv](coverage.csv). The fields `mae_train` and `mae_full` both measure held-out errors, with the suffix naming the source of the scales. Fold 4 is the last fifth. The range columns in checks.csv always describe extrema, including on rows reporting the z-score experiment.

To check directly against the pinned source rows, then refit all networks in a new directory, use the following commands in a clean Python environment with internet access. The first data step suffices to check the range findings without training.

```sh
python -m pip install numpy==2.3.5 duckdb==2.0.1
python ranges.py --download
python run.py --out rebuild
python -S verify.py rebuild --write
```

Compare `rebuild/summary.csv` with `summary.csv`. Source digests should agree exactly. Floating-point differences on other CPUs or math libraries can change fitted results. We used Python 3.12.16, one computing thread, NumPy float64, squared-error training loss and Adam. The frozen design gives the seeds, optimizer budget and evaluation weights.
