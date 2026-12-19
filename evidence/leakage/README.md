# Does seeing a test video during training change which classifier wins?

**Nightbench · PushT transfer test · 19 December 2026**

**The winner stayed the same on PushT.** In a controlled experiment, both video classifiers scored higher on attempts they had practiced. The final-frame classifier led under both conditions. This repeats the familiarity effect but limits how far we can generalize the earlier xArm ranking reversal.

| Model | Video held out | Copy in training | Gain in percentage points | Wrong → right | Right → wrong |
|---|---:|---:|---:|---:|---:|
| Final image | 432/618 (69.90%) | 454/618 (73.46%) | +3.56 | 38 | 16 |
| Average across eight images | 383/618 (61.97%) | 418/618 (67.64%) | +5.66 | 43 | 8 |

Each row uses 206 recorded attempts and three training seeds. Copies were introduced for this test. The results measure how accurately models predict a label in one archive. They cannot tell us how often real training sets leak, or how reliably a robot completes the task.

**Why the baseline matters.** On unfamiliar videos, the final-frame model tied the accuracy of always predicting a negative. It correctly detected 109 of 186 positive cases across seeds and made 109 false alarms. With the two labels weighted equally, it scored 66.69% on new attempts and 71.53% on familiar ones. The eight-frame model scored 64.38% and 70.58%, respectively. Always predicting a negative scores 50% on that measure.

## What held up

In the primary run, each of three starting seeds and each omission of one of ten evaluation groups kept the final-frame model ahead in both conditions. Omitting one group at a time left a familiarity gain of 2.36–4.12 points for the final frame and 5.20–6.09 points for eight frames.

Using epoch 30 instead of validation to select a checkpoint kept the winner but changed which model gained more. The final-frame model gained 8.90 points and the eight-frame model gained 6.96. These tests give no stable basis to say one architecture is more vulnerable.

A second assignment of the same clips to pairs and groups also kept the final-frame model ahead in both conditions. At the validation checkpoint the final-frame model gained 5.83 points (440 to 476 correct), and the eight-frame model gained 5.99 (386 to 423). Across all four combinations of assignment and checkpoint, familiarity improved pooled accuracy for both models. The xArm ranking reversal appeared in zero of those four comparisons. These comparisons reuse the same clips.

## What was tested

The [Nightbench xArm case study](https://github.com/H-Brian/nightbench/tree/ae1e8494bfa8208b10a908043cffdf05fd990856/studies/xarm-video) found that a final-frame classifier led on familiar videos, while an eight-frame classifier led on the same videos when unseen during training. On 2,394 decisions per condition, the final-frame classifier led by 21 when familiar and trailed by 42 when new. We wrote down that exact pattern as our directional test before training on a new task. A tie or either model leading both ways fails the criterion. This is one test of transfer. We deliberately introduced the training copies.

In the PushT simulation, a round pusher maneuvers a T-shaped piece toward a target. These classifiers watch recorded attempts and estimate whether the archived score ever reaches a threshold. They never control the pusher. We reimplemented the two lightweight classifiers and frame sampling used in the [Irabaruta and Hime course project](https://github.com/noryve-03/final_project/tree/2949adefe611a7a8d6f64fe6ec56ca36dcd45e05), using its [PushT label](https://github.com/noryve-03/final_project/blob/2949adefe611a7a8d6f64fe6ec56ca36dcd45e05/src/dataset.py) and the same frozen pretrained visual encoder as the xArm study. This is a new experiment on PushT. We used our own paired assignments.

## Input checks and a warning about the labels

There are 206 distinct demonstrations and 25,650 rows in [the image release](https://huggingface.co/datasets/lerobot/pusht_image/tree/1b84c4882e2ab57ccfa3135e4becec6448a32f22). We found no common encoded image bytes among its 25,613 distinct frames and the earlier [xArm source](https://huggingface.co/datasets/lerobot/xarm_push_medium_replay_image/tree/3a5e05ff2f34d592afbbc25065045fd08e9aca33)'s 20,000. All 1,854 frame positions selected for PushT contained distinct image bytes. This screen does not identify visually similar images or check the encoder's pretraining corpus.

The label is peak recorded next.reward of at least 0.5. That gives 62 positives on the image release. The [alternate release](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) agrees exactly on positions and commands for every row but gives all 206 clips a positive label at that cutoff. The test is specific to the image release's labels. It cannot establish that a model correctly judges actual task completion. A model always answering negative would score 144/206 (69.9%) on raw accuracy and 50% on balanced accuracy.

## Comparison design

Each video was scored once with a matching copy present in training and once without it, for each classifier and each starting seed. In each of ten groups, pair members have identical labels and similar recording lengths. The average within-pair length gap was 1.67 frames, the maximum 17. We reserved the next group for validation and put each remaining recording into training twice. For every test pair, the first training run replaced a repeat with one member of the pair. The second run replaced that same repeat with the other member. The two runs judged both videos. This swaps 10 or 11 clips together, which limits attribution to any individual example. Each run trained on 324–332 rows in 630 updates. The smaller sample means fewer updates than the xArm study, which had 2,400. The two classifiers differ in feature representation and layer normalization as well as frame count. The first uses the final image's classification token. The second averages patch features across eight evenly sampled images and applies layer normalization. The final frame is outside the eight positions sampled by the second classifier.

The primary test uses assignment 20261219, seeds 0–2 and the earliest checkpoint maximizing validation F1, the harmonic mean of precision and recall for positive labels. Each classifier yielded 618 decisions under each condition. We called a clip positive if the predicted probability was at least 0.5. We repeated the experiment for another assignment, and also checked the last checkpoint. The 240 fits cover two assignments, ten groups, three starting seeds, two training sets per group and two classifiers. The same 206 episodes contribute to each comparison. Training sets overlap across groups. The group-omission and seed ranges summarize sensitivity to particular cases and starting points. Repeated predictions and overlapping training samples rule out treating them as independent trials. See [the analysis plan](PLAN.md) and [diagnostics](SUPPLEMENT.md).

## Recheck without downloading anything

Run `python check.py` inside this folder with Python 3.12, assertions enabled. It uses only the Python standard library. It regenerates all paired training assignments, checks each scored video's membership in training, and recalculates [results.json](results.json) and [summary.csv](summary.csv) from [predictions.csv](predictions.csv). The prediction file includes the model, fold, assignment, starting seed, probability, chosen epoch and whether the video was familiar. The row order in clips.csv gives the original episode index starting at zero. screen.json records the image byte check and label counts from the data pass. Checking those image bytes independently requires the original files. In summary.csv, accuracy and balanced accuracy are fractions and the gain is in percentage points. 'Selected' is the validation choice and 'last' is epoch 30. 'Final' is the last-image classifier and 'average' is the eight-image classifier.

## Run from scratch

From this study directory on Linux, use a fresh working directory and enough free space for the pinned inputs and PyTorch installation. The Python scripts download and verify the public files named in [sources.json](sources.json) when building their cache. Only one of the byte-identical historical xArm datasets is downloaded. The source key references the original code for attribution. No external repository code needs to be downloaded. The pinned files total about 247 MiB. Allow several GB for packages and working memory.

```sh
study="$PWD"
mkdir fresh && cd fresh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
python -m pip install -r "$study/requirements.txt"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
python "$study/encode.py"
python "$study/train.py"
python "$study/check.py" --write
python "$study/check.py"
diff -u "$study/summary.csv" summary.csv
```

The ViT runs in float32 and caches representations in float16 before the classifiers use them in float32. Platform and version differences can affect a chosen checkpoint. Compare aggregates and selected epochs before expecting exact numerical agreement.
