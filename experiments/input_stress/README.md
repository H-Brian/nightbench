# Does a parked joint change what a robot sees?

Imagine teaching a two-arm robot to pick up a cup with its right hand. The other hand stays parked. Later, a sensor on the parked arm sends a slightly different number. The software may magnify that tiny change before the model even sees the cup.

[**Open Nightbench Input Lab**](https://rumirobotics.netlify.app/input-lab/) to inspect that effect on your own files. The [offline calculator](Nightbench-Input-Lab.html) opens in a browser after download. It includes a synthetic example and an interactive comparison of two experiments on public recordings. No account, uploads, robot, or GPU required.

**First check whether the input is real.** A constant slot can be padding. A value that always stays zero creates no change. Only a signal that can shift in your setup warrants a closer look.

## Why build this?

A builder [reported this failure pattern in LeRobot](https://github.com/huggingface/lerobot/issues/5289). [LeRobot Doctor](https://github.com/jashshah999/lerobot-doctor) already checks for zero variation. Nightbench asks how much your measured or hypothetical change gets amplified, including when the saved spread is small but positive. The check can use the settings packaged with a trained model, which can differ from the original dataset.

In LeRobot's [MEAN_STD transform](https://github.com/huggingface/lerobot/blob/7b8becc3678ce997f3ed942d2f46db538642b266/src/lerobot/processor/normalize_processor.py#L352-L365), the software subtracts the training average and divides by the training spread (standard deviation) plus a small number called epsilon. An input change of 0.2 divided by a spread of 0.00000148 plus 0.00000001 gives a change of about **134,228** at the model input. The amount the model actually uses that input is a separate question.

## What happened to predictions?

We trained two kinds of small models on [left-arm](https://huggingface.co/datasets/xlerobot-team/xlerobot-left-pick-cup-sep3-20260903-2015/tree/11f3ba38356a496c9c75a568079acc26734b21e0) and [right-arm](https://huggingface.co/datasets/xlerobot-team/xlerobot-right-pick-cup-sep2-trim-20260906/tree/a1b30028e5ffb5a666acbbdac752fa3fee5c576d) cup demonstrations. The job was to predict the six commands for the active arm from 17 readings recorded at that instant. We saved the last six of 29 left-arm demonstrations and the last 11 of 51 right-arm demonstrations for testing.

We then added **0.001 in the original recording units** to the first head motor in each held-out frame. The head had been fixed throughout both collections. We chose this offset as one of four hypothetical examples. We don't know whether that change can occur on a real sensor. The command targets stayed the same.

| Training collection | Change reaching model | Neural network error before → after | Linear model error before → after |
| --- | ---: | ---: | ---: |
| Left arm | 0.193 | 0.580 → 0.584 | 0.547 → 0.547 |
| Right arm | 7.799 | 0.099 → 1.081 | 0.087 → 0.087 |

Lower error means a closer match. We divided each command's absolute prediction error by its training standard deviation and averaged over all six outputs and test frames. These numbers are **not percentages**. The neural results are medians across five random initializations. The right-arm error rose in all five runs, from 0.096–0.101 to 0.947–1.535. The same offset on the moving shoulder left the right-arm median near 0.099. On the second head motor, it was 0.098.

**Why did the models disagree?** A centered constant input was always zero during training. The linear fit assigned it zero weight. The neural network's random starting connections to this input received no training signal, so they still influenced predictions when the input changed. Restoring that input to its original value restored predictions in the paired control. This is an intentionally simple example of one mechanism. A large input shift alone cannot establish that a trained robot will fail.

The experiment uses exact training means and training spreads for moving inputs. For the fixed head readings we deliberately used each collection's published spread as the stress-test scale. Those values describe the entire collection, differ between the two datasets and do not reflect the zero variation seen in the rows. The resulting sensitivity is conditional on that choice. No estimate here measures camera-based control, a physical motor response, or success at picking up a cup.

[Protocol](protocol.md) · [Training code](predict.py) · [All 156 paired and baseline evaluations](results.json) · [Pinned sources](inputs.json)

## How specific is this?

- **Broad comparison.** We checked all 128 v3 layouts in Nightbench's [earlier filtered search](../../examples/SURVEY.md), including smaller collections. One lacked state statistics. Across the remaining 127, none of 808 state channels reported either identical minimum and maximum or zero standard deviation. This is a metadata check of a convenience sample. It includes related releases and does not rule out tiny spreads.
- **Targeted examples.** We checked all 6,507 left-arm frames and 13,307 right-arm frames. Each had 11 fixed channels. Nine had a reported standard deviation of zero. The other two, both head readings, had a positive reported spread despite identical values in every row. In a [separate dual-arm collection](https://huggingface.co/datasets/xlerobot-team/xlerobot-pick-cup-lr-merge-20260904/tree/c3f58d5aa35ee69becc0c15fecc2dcbb180ea2e1) none of 17 channels stayed fixed over 60,464 frames. We did not determine the source of the statistics discrepancy.
- **Saved settings.** We chose three examples after looking at public model settings. In an [ACT cup model](https://huggingface.co/Suyang99/xlerobot-act-cup-grasp-right/tree/fd1ecc98b5992ad0daf1cb1301fe81a0a518ab0c) a hypothetical 0.2 shift produces 115.08 normalized units on channel 5 and 0.007 on channel 11. A [SmolVLA processor](https://huggingface.co/TOMTOMFACE/smolVLA_xlerobot_right_grip_chili/tree/4eca2c6498941cee6f32bf67dc511fed8061e496) has three channels with equal bounds and positive spreads. A [towel-folding ACT processor](https://huggingface.co/songjr/xlerobot-fold-towel-act-20261124/tree/08681b055c05875fbf2d72e4035540576cc8da21) has none. These checks inspect only the saved input settings. We did not execute those models or assume they were trained on the cup recordings above.

## Use your own files

Download the HTML and open it locally. Choose a dataset's `meta/stats.json` or a normalizer's F32 `.safetensors` file. The browser assumes MEAN_STD. Confirm the mode and epsilon separately. The command line checks the mode and epsilon in a saved processor configuration and can also read logs.

From the repository root, install Python 3.10 or newer and run the following commands in a virtual environment. Replace the paths with your own. For a dataset alone, the base package is sufficient.

```sh
python -m pip install ".[processor]"
nightbench stress path/to/dataset --delta 0.001
nightbench stress path/to/policy_preprocessor.json --delta 0.001 --format json
nightbench stress path/to/policy_preprocessor.json --trace idle.csv
```

- `--delta` reports the absolute change at the input from a hypothetical shift on each channel. Dataset estimates assume MEAN_STD and epsilon 1e-8. An equal number can mean different things for angle, position, and speed. Read each channel separately.
- `--trace` uses a local CSV of raw sensor readings. Export only the relevant columns in the exact units and order expected by the model. Use zero-based state indices as headers. A subset and reordered columns are fine if their indices are correct. The tool cannot verify sensor mapping.
- For a trace, the main score is the greatest absolute distance from the training mean after scaling. The separate span is peak-to-peak variation after scaling. A stationary but shifted sensor can have a large distance and zero span. An intentionally different pose can also have a large distance.
- An optional `--limit` is your own threshold on the main score. Exit 1 means at least one checked channel exceeded it. Exit 0 means the calculation completed without exceeding a supplied limit. Exit 2 indicates invalid or unsupported input. There is no universal safe limit.
- Only one MEAN_STD state normalizer with matching one-dimensional statistics is supported. Supply the configuration and its sibling tensor file as regular files. The check uses ordinary floating-point arithmetic and does not emulate rounding in low precision, other processing steps, clipping, remapping, or any network. No input file is edited.

Try a synthetic trace with no downloads. The second column is state index 4. It stays at 1.0 while the training average was 0.8. Its normalized span is zero, yet its distance from the training mean is about 134,228. Looking only for noisy readings would miss this steady shift.

```sh
nightbench stress experiments/input_stress/demo-stats.json --trace experiments/input_stress/demo-idle.csv
```

```csv
1,4
4.2,1.0
4.3,1.0
```

## Reproduce from scratch

From the repository root after installation, use a dedicated cache directory outside the repository. The script downloads 143 public files totaling about 5.5 MB including three Parquet files, verifies every SHA-256 digest, retrains the models, and compares the results with saved values. It skips all videos and pretrained weights. For a second run use `--offline` with the same cache.

```sh
python -m unittest discover -s tests -v
python experiments/input_stress/reproduce.py --cache ../input-lab-cache
nightbench stress ../input-lab-cache/act --delta 0.2
```

Tested with Python 3.12, NumPy 2.3.5 and 2.5.5, DuckDB 2.0.1, and safetensors 0.8.0. Random seeds are fixed. Numerical libraries can produce small differences. Only summary data and derived measurements are included.

**Next useful evidence.** A matched log from a parked joint and the same robot's saved processor would tell us which shifts actually occur. A replay through that model with fixed camera inputs would then test whether its commands change. Until then, this remains an experiment.
