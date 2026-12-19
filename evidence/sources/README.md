# How a published result can change with the setup

**A different model package can change the image the robot receives. A different simulator version can move an object before the robot even acts.** These two examples check public files. They do not require a robot or a large model.

## What we could verify

| Question | Observation | Limit |
| --- | --- | --- |
| NB-001 • Did FastWAM apply the same adjustment twice? | One package turns example image values 0, 0.5 and 1 into −3, −1 and 1 instead of −1, 0 and 1. The earlier package and the recommended mirror give the expected values. | This is arithmetic on saved settings. It cannot establish why any specific model run failed. |
| NB-002 • Did a simulator update change a published LIBERO result? | For the same 50 starting scenes, 47 successes became 35. The bowl began on its support in all 50 earlier runs and none of the later ones. | We recounted the published trial rows. We did not run the large policy. |

Use Python 3.11 or newer from this directory. The default commands use the saved values. The optional fetch commands check the pinned source files.

## Check the FastWAM example

Run `python fastwam.py` to recompute sample pixel values from extracted settings. Run `python fastwam.py --fetch` to download nine small files listed in downloads.json, check their hashes, parse the safetensors header and float values, compare both visual modes and reproduce settings.json. No policy weights or model execution. Rounded to five decimal places with the processor's epsilon.

1. [LeRobot v0.6.0 normalizer](https://github.com/huggingface/lerobot/blob/30da8e687a6dfc617fcd94afc367ac7071c376ce/src/lerobot/processor/normalize_processor.py#L329-L362) returns the input for identity mode or absent statistics. Otherwise the mean/std branch applies the stored shift and divisor.
2. [The image encoder](https://github.com/huggingface/lerobot/blob/30da8e687a6dfc617fcd94afc367ac7071c376ce/src/lerobot/policies/fastwam/wan/modular.py#L1062-L1086) then doubles values and subtracts one. We modeled these two operations algebraically on 0, 0.5 and 1. The older ZibinDong revision also declares MEAN_STD but lacks image statistics. Looking at the mode alone can misclassify it.
3. [Issue 5116](https://github.com/huggingface/lerobot/issues/5116) describes this error and reports interventions. [The merged documentation change](https://github.com/huggingface/lerobot/commit/b17112c5beabb19c8653763061a3f5477ec5c885) points to a different package. [KnownRobot also engaged](https://github.com/huggingface/lerobot/issues/5116#issuecomment-6563975171). Credit for the diagnosis belongs with the original reporter.
4. [Ai2](https://github.com/allenai/vla-evaluation-harness/blob/50ae01c2255aba17b60672fc2b752e747b516ee6/docs/reproductions/lerobot.md) recorded separate failed runs. This audit cannot establish the exact bytes Ai2 ran, attribute those failures solely to image scaling or validate later success claims.

## Recount a result a maintainer acted on

Run `python libero.py` for the paired comparison of VLA-JEPA on LIBERO Spatial task 5. Run `python libero.py --fetch` to check the [original public rows, run metadata and evaluation script](https://github.com/Maximellerbach/LIBERO/tree/8ad42091bde400f6f0960a12bf193423609cc535) linked from [merged change 6](https://github.com/huggingface/LIBERO/pull/6). The script verifies file digests, compares reported settings, and extracts the IDs of successful trials, published support indicators and rounded offsets. No upstream code is executed.

The exact two-sided test uses a fair sign flip on the 16 discordant pairs. Interpret it conditionally on those layouts and its assumptions. Repeated initial geometry can create shared effects. Matching hashes in metadata do not authenticate hardware execution. Both reset and subsequent physics change with the engine version. This is a calculation from existing results. A rollout reproduction would require a new policy run.

## Check upstream revisions

Run `python watch.py` to see ten saved public model and dataset revisions and which findings reference them. Run `python watch.py --live` to compare the public main branches with those revisions. Exit 0 means unchanged, 1 means a revision needs review and 2 means a check was unavailable. A new README can change a revision without changing any numerical result.

The command only reads public metadata. It does not run new code or edit the evidence. Compare changed files before deciding which test to repeat.

## Paired can attempts

**Two attempts can start in the same scene and teach opposite lessons.** This is finding NB-010. Keep both attempts and consider grouping by scene when you want a test of unfamiliar scenes.

[Stanford’s robomimic release](https://robomimic.github.io/docs/v0.3/datasets/robomimic_v0.1.html) describes a paired can-moving task. For each starting scene a person made one good attempt and one unsuccessful attempt. This is a useful test for tools meant to keep related examples together. The two actions can legitimately be very different even though they start from the same scene.

We compared the 71 numbers at the start of every attempt against every other attempt, covering 19,900 possible pairs. In this file, adjacent even and odd demonstration IDs appear to correspond to the 100 intended pairs. One member of each has positive total reward and one has zero. We used this ordering as a reference. There is no separate verified scene ID in the comparison.

| Maximum absolute difference allowed in each number | Reference pairs recovered | Other pairs linked |
| --- | ---: | ---: |
| Exact equality | 84 of 100 | 0 |
| 0.000000000001 | 100 of 100 | 0 |

The largest difference inside a pair was about 2.22 × 10⁻¹⁶, consistent with floating-point rounding. The closest other pair differed by at least 0.032 on one coordinate. The tolerance was chosen after inspecting these data. A different simulator, coordinate system or noisy physical sensor needs its own check.

The publisher kept all pairs together in the supplied training and validation groups. This is a positive control for grouping. It provides no evidence that the publisher leaked test data, that initial-state matching identifies copied movements, or that model performance changed.

### Recount from the original file

Use Python 3.12 with h5py 3.14.0 and NumPy 2.3.5. Download [the 43 MB Can Paired HDF5 file](https://downloads.cs.stanford.edu/downloads/rt_benchmark/can/paired/low_dim_v141.hdf5) and run the two commands in this directory. The script checks the file digest before reading values. The repository supplies only code and derived counts.

```sh
python can_pairs.py low_dim_v141.hdf5 > local.json
diff -u can_pairs.json local.json
```

Study context • [Mandlekar et al., CoRL 2021](https://arxiv.org/abs/2108.03298). This is an independent check on the robosuite 1.4.1 release of the data. It does not recreate the paper’s training runs.
