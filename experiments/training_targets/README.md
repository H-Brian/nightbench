# Who gave the commands in a robot training example?

**Checking the first command misses later handoffs.** In 49 successful SO-101 pen pickups, 495 sequences started under software control and included a human correction later. Ignoring those corrections reduced average command prediction error by just **0.03%** in our matched comparison. We would keep the control history and let builders decide which examples to use.

[Explore a handoff](https://rumirobotics.com/data-verification/#training-targets) · [Reproduce the checks](METHODS.md) · [Source configuration and prior work](configuration/)

## Try it on a recording

Run from this folder with Python 3.12. This read-only prototype is separate from Nightbench Inspect. It needs all the command tables and the dataset description. No video, model, or robot is required.

```sh
python -m pip install pyarrow==22.0.0
python check_commands.py ./my-dataset --horizon 100
```

First verify that the recorder marks human commands with 1 and software commands with 0 in `is_intervention`. Use `--column` for another name. Set the horizon to the number of consecutive commands the model learns from one observation, including the current command. Missing or ambiguous flags stop the check. [Assumptions and output fields](METHODS.md#try-the-read-only-command-audit)

For example, in attempt 34 the person took over at command 233, counting from zero. A 100-command example starting at 134 ends with that first correction. A start at 133 finishes just before it. The reader reports the affected starts as `[134, 233)`, meaning 134 through 232.

## How much help gets through?

We checked the [published SO-101 recordings](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85) against the [project’s success filter](https://github.com/TakuyaHiraoka/LeRobot-Playground/blob/e56196c0afea029da212b6b518226eda3ddf8056/train_act_filtered.py#L50-L98). Five of the 49 successes included human control for 1,098 of the 17,437 commands. The released training configuration lists the same 49 IDs but leaves the dataset revision unspecified. We cannot reconstruct which examples the author’s model actually saw.

LeRobot 0.4.4 returned the expected commands and padding at all 17,437 starts. Among software starts, the same 495 human commands appeared **24,750 times** across overlapping sequences. Padding is excluded. These are [possible targets](results/commands.json), counted before sampling.

**Discarding whole sequences can cost useful data.** Here every software command still appeared somewhere after dropping all mixed sequences. In a [second set of 563 attempts](oracle/ORACLE.md), the same rule lost 10,042 of 86,907 software commands at length 100 and none at length 30. That comparison used command indices alone.

## Did training change the predictions?

We trained the output layer of a [public ACT model](https://huggingface.co/TakuyaHiraoka/act_so101_pick_diverse_objects/tree/4cbf28905b71f874a9e10123b01099c0e758bfcf) on 20 attempts and tested it on 29 from other video files. ACT predicts a sequence of commands from an image and the arm’s joint readings. The scores show the average absolute distance from the recorded commands after scaling each component. Lower is closer. We ran CPU training on recorded wrist-camera images. We did **no simulated or physical pickup trials**.

| Output-layer comparison | Starting images per pass | Human targets per pass | Sequence error | First command error |
|---|---:|---:|---:|---:|
| Original model | — | — | 0.373870 | 0.08944 |
| Train on all starts | 242 | 3,650 | 0.366892 | 0.09258 |
| Train on software starts | 205 | 807 | 0.367485 | 0.09246 |
| Same starts, ignore human targets | 205 | 0 | 0.367375 | 0.09241 |
| Same starts, hide 807 other targets | 205 | 807 | 0.367878 | 0.09217 |
| Drop mixed sequences and human starts | 189 | 0 | 0.367894 | 0.09159 |

The matched comparison used the same 205 images, order, and update count within each of [five shuffles](results/head.json). Ignoring human commands lowered error by 0.016% to 0.056% across shuffles. Only two of five test files improved on average. All shuffles reused the same recordings. Training on everything gave the best sequence score and used more examples. The unchanged model predicted the first command best. We cannot infer better pickup success or conclude that the two training choices are equivalent.

## What changes if we concentrate on handoffs?

Two exploratory runs updated all 51.6 million parameters. We deliberately used just 15 examples spanning handoffs, with three updates per condition. Here 750 of 1,500 command positions came from a person.

| Full-model sensitivity run | Include corrections | Ignore corrections | Relative change in error |
|---|---:|---:|---:|
| [Original order](results/stress.json) | 0.56581 | 0.55659 | −1.63% |
| [Reverse order and new seed](results/reverse.json) | 0.57012 | 0.55231 | −3.13% |

Removing 750 early positions instead left 500 human targets and scored 0.58462 in the second run. Each takeover continued to the end, so dropping human targets also dropped the later commands. These tests cannot isolate the effect of human control. They used one observation per test attempt and a different scaling rule that included test rows. Compare values only within a row.

A [separate probe](results/probe.json) changed only the human commands. Excluding them from the prediction error left a tiny change in model output after training because ACT also reads targets through a training-only encoder. Hiding them from both paths gave zero measured change on these examples with fixed scaling. [Methods, alternative tests, and limitations](METHODS.md)
