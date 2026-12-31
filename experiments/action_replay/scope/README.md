# Which demonstrations set the scale?

A model can learn from two demonstrations while its input settings describe many more. Before comparing runs, check which examples supplied the averages and spreads used to rescale sensor readings and commands. A common scale can be a deliberate control. A study about what a builder can achieve with only two recordings may need a second comparison using just those recordings to set the scale.

## A check on four published models

We inspected the four toaster [ACT releases](https://huggingface.co/sameer-s1/physical-ai-observability-policies/tree/cd12513e5eb967ca1146b3d53fe848b7d60084a4) accompanying [Toward Observability in Physical AI](https://github.com/sameershah21/physical-ai-observability). Each model's training configuration names the same [64-episode collection](https://huggingface.co/datasets/sameer-s1/bread-in-toaster-dataset-v1/tree/7e447c3d7996640d8ba499b5bf694a7934b5be02) and selects the first N episodes.

**All four saved normalizer files are byte-identical.** Their frame counts, minimums, maximums, means, and standard deviations match the full collection's published statistics after conversion to float32, for both state and action. Each reports **32,670 frames**.

The last two columns count channels where at least one saved bound extends beyond the range in the selected rows. Each arm contributes six channels.

| Selected episodes | Selected frames | Sensor channels outside | Command channels outside |
| ---: | ---: | ---: | ---: |
| 2 | 1,788 | 12/12 | 12/12 |
| 8 | 7,153 | 10/12 | 11/12 |
| 29 | 17,001 | 9/12 | 10/12 |
| 58 | 29,985 | 1/12 | 1/12 |

For example, the right gripper reading never changes in the first 29 demonstrations. The saved standard deviation is 2.197 in recording units. All saved bounds match the full rows exactly. The largest absolute discrepancy between a saved standard deviation and a direct full-data calculation was 0.000269 for sensors and 0.000423 for commands, rounded to six decimal places.

**Limits.** We inspected the saved files. The training configurations leave the dataset revision unspecified. We cannot establish exactly what happened during training, infer that additional examples supplied training targets or show a change in performance. We did not identify which episodes were used for evaluation. To measure an effect, retrain under each scaling rule with identical training examples, initializations, and evaluation scenes.

## Related checks

[Sapien1](https://sapien1.com/research/lerobot-split-normalization) studied a proposed split using published summaries. [LeRobot PR 5596](https://github.com/huggingface/lerobot/pull/5596) proposes training-only statistics with an evaluation split. Here we compare the files distributed with trained models against the actual rows in their listed subsets. A saved scale can cover more demonstrations by design.

## Run it locally

From this directory with Python 3.10 or later and the three dependencies below, run the following. The reproduction script downloads about 0.9 MB of pinned public files, verifies SHA-256 hashes, and recomputes [the summary](summary.json). Later runs can add `--offline`. No video, model weights, or robot are needed.

```sh
python -m pip install numpy duckdb safetensors
python reproduce_scope.py --cache /tmp/nb-toaster
python scope_probe.py /tmp/nb-toaster/data /tmp/nb-toaster/model/toaster-02-demos-020000 --details
python -m unittest discover -s . -p test_scope.py
```

To check your own release, replace the two directories passed to scope_probe.py. Provide a complete local LeRobot dataset with contiguous episode and frame IDs, float32 state and action vectors, named channels, Parquet shards, and metadata. The policy folder needs `train_config.json`, `policy_preprocessor.json`, and its sibling MEAN_STD normalizer file. Confirm that the dataset, revision, units, and channel order match the policy. The tool assumes that correspondence and loads the numeric rows into memory.

Indices start at zero. The JSON compares each saved vector against the published metadata in float32, then reports count, bounds, and largest absolute differences from each row sample, including population standard deviations computed in float64. The optional details show each channel. No universal tolerance or pass/fail label is imposed.

[Source manifest](sources.json) · Model and dataset repositories by sameer-s1 list Apache-2.0. Only derived measurements are included here.
