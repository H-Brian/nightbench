# How to reproduce the xArm video case study

[Back to the case study](README.md) · [Original analysis plan](DESIGN.md) · [Follow-up analyses](SUPPLEMENT.md) · [File revisions and digests](manifest.json)

Start in `studies/xarm-video` with Python 3.11 or 3.12. Keep assertions enabled. Each recording has a binary label. A peak reward of at least −0.25 counts as success. Accuracy measures how often the predicted label agrees with this rule.

## Check the results offline

`python compare.py` needs only the Python standard library. It reads the matched predictions and prints the totals, the margins between models, and how often the ranking changes. To do a deeper check, install NumPy in your environment and run the following commands in order.

```sh
python check.py
python compute.py
python compare.py --write
```

The first command checks the splits and matches every probability in the paired tables to the saved model outputs. It also checks the additional 60 training runs. The next two commands regenerate the summary tables, comparison, and chart. They do not run a neural network. The files below live in [run](run/).

| File | What to look for |
|---|---|
| logreg-metrics.json | Main last-frame results. Values use fractions, so 0.03 is three percentage points. |
| logreg-folds.csv | Accuracy on ten held-out groups and the paired exposure difference within each. |
| logreg-paired.csv | One row for each video and model seed with both predicted probabilities. |
| avgpool-metrics.json | The original eight-frame averaging baseline. |
| latepool-metrics.json | Additional control using the final eight input positions. |
| archive-summary.csv | Results from 20 model configurations, two source mixtures, three training seeds each. |
| sensitivity.csv | Repeats with new starting points, new assignments, and both checkpoint rules. |
| comparison.csv | Correct predictions per condition and differences in percentage points for all seeds, each seed, and each omission. |
| partitions.json | Exact partitions and swaps used for the main results. Source IDs 0–799 represent the two copies of each video. |
| *-agreement.csv | How closely each CPU refit reproduced the original published decisions. |

## Recount the original study independently

The [original project](https://github.com/noryve-03/final_project/tree/2949adefe611a7a8d6f64fe6ec56ca36dcd45e05) is a university course project. Freeman Irabaruta and Oliver Hime made their code and model predictions public. This folder contains independent analysis scripts, numeric outputs, derived labels, and split assignments. It omits the original authors' code, raw images, pretrained weights, and unpublished materials.

To download the pinned source and recount all 120 published xArm prediction files from their probabilities, run the following in the study directory. These commands require NumPy and import Python code from the pinned project. Use an isolated environment. The temporary folder keeps all downloads outside the repository. The audit compares saved IDs, labels, accuracy, and F1 with the original repository. Keep assertions enabled.

```sh
study="$PWD"
(
  cd "$(mktemp -d)" || exit 1
  mkdir run
  cp "$study"/run/labels.csv "$study"/run/logreg.jsonl "$study"/run/avgpool.jsonl run/
  python "$study"/fetch.py --archive-only &&
  python "$study"/audit.py &&
  python "$study"/verify_archive.py
)
```

## Train the classifiers from the public inputs

The complete CPU study reads four historical Parquet files, verifies both sets of file digests, encodes 9,439 distinct input frames with a frozen vision transformer, and trains small classifiers. Allow several GB for temporary files and packages. Inputs are fetched by direct HTTPS from GitHub and Hugging Face. If a digest changes, check the pinned sources before proceeding. An archive repacked by a provider may require fresh verification.

These Linux commands start in the study directory. They install the study dependencies separately from Nightbench, fetch the pinned project and execute its model code. Use a fresh directory outside the repository for the downloads and outputs.

```sh
study="$PWD"
mkdir -p "$HOME/nightbench-runs"
cd "$(mktemp -d "$HOME/nightbench-runs/xarm.XXXXXXXX")" || exit 1
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
python -m pip install -r "$study"/requirements.txt
python "$study"/fetch.py
python "$study"/replicate.py
```

The new results are in the working directory under `run/`. Keep this shell open for the following commands. The script refuses to overwrite an existing run. To check one of the original authors' training loops against the local implementation after training, run `python "$study"/original_check.py` there on CPU. The default check uses an in-process batch loader with the persistent loader's random order. Use `--native-workers` where native PyTorch worker sharing is available.

### Optional attention model

The archived attention scores are recomputed from saved predictions. Fresh full training of that larger model was outside this CPU run. The script below reuses the extracted patches and the original encoder definition. It detects a CUDA device when a suitable PyTorch build and hardware are present. The first invocation times two small training steps and saves no model. The second requests six full training runs, so check resources and costs first. Both assume the fresh working directory after completing the CPU study.

```sh
python "$study"/temporal.py --batch 2 --steps 2
python "$study"/temporal.py --train --cases combined42 grouped42 --seeds 0 1 2
```

No cloud jobs are submitted by these scripts. A GPU run using these CPU-encoded inputs may differ from the original GPU feature extraction. The optional script writes one JSON file per case and seed. To run the paired design, the case names are a0 and b0 through a9 and b9. These fitted models require separate analysis from the saved results.

## Interpretation and controls

* **Archived data.** The upstream loader did not pin dataset revisions. The historical revisions in manifest.json match all published clip lengths, peak rewards, labels, and frame mappings. Across both repositories the four historical data files have identical digests. Comparisons use the archived frame indices, preserving the repeated timestamps in 587 of 800 recordings. For these 587, the last eight inputs contain four distinct frames, each twice.
* **Model.** We used the original classifier definitions and matched the pretrained model name, recording the exact weights digest in the manifest. The authors did not pin a weights revision. CPU float32 ViT inference is cached to float16 and restored to float32 for training. Their GPU encoder used float16 arithmetic. The fixed average of patch features can be computed once, before the model's trainable normalization and linear layers. Across 12 original-split refits, all 1,440 threshold decisions agreed. Probabilities differed slightly. Two of 12 selected checkpoints changed, both on the single-source split. [Final frame, seed 1](run/logreg-agreement.csv) selected epoch 24 here versus 27 in the archive. [Eight frames, seed 0](run/avgpool-agreement.csv) selected 20 versus 23. The first model uses the final image’s classification token. The second averages patch features over frames. They differ in how they summarize images as well as how many images they use. The original single-frame training loop with an in-process loader produced identical probabilities to our faster run for combined seed 0.
* **Training.** Seeds 0, 1, and 2. Class-weighted binary cross-entropy, batch size 16, SGD with Nesterov momentum 0.9, learning rate 0.003, weight decay 0.0005, gradient clipping at 1.0, cosine decay, and 30 epochs. All equal-budget runs schedule 2,400 updates. Select the earliest epoch with the highest validation F1, predict success at 0.5, and score the fraction correct. The original single-source run schedules 1,200 updates. Different checkpoints can win for different models.
* **Primary paired comparison.** Each video gets a prediction from a model with one copy of that video in its training set and one from a model without it. Two training sets differ by 39 or 40 swapped examples per fold. A matched example has the same label and original frame count. Initialization, batch positions, validation videos, and optimizer schedule are held fixed. This estimates the effect of exchanging matched examples in this protocol. A single example is not changed in isolation. Two unpaired videos enter the clean evaluation only. The 798 distinct paired videos each contribute three seed-level comparisons. Training sets overlap across folds, so the 2,394 pairs are dependent.
* **Grouped evaluation.** The clean test cycles over all 800 recordings in ten disjoint groups of 80. Validation uses the next group. The 640 training clips each appear twice to preserve 1,280 training rows. Each test video is scored once per seed. The clean ten-group result and the paired unfamiliar result involve different training pools.
* **Fixed original exam.** The supplementary experiment reserves the entire original test before validation and training. The resulting pool has only 508 distinct training clips. It addresses a practical cleanup question. The paired comparison provides a better estimate of the effect of familiarity.
* **Execution.** The main study has 102 fits per classifier. Nine fits cover the two original splits and one grouped version, three replay the fixed exam, 30 rotate through the ten clean test folds, and 60 run the matched test in both directions. The extra 60 fits for the single-frame model change the random assignments. This makes 366 fits in the main and supplementary tables. They share the same frozen image encoder. Numerical and implementation cross-checks are excluded from that total.
* **Scope.** The controlled study trains two of the original lightweight models plus a new late-frame average control. The attention model's apparent 20.1-point gap compares 132 familiar entries with 28 others drawn from different videos. Only 22 distinct videos are in that second group. It cannot identify the effect of leakage.

## Two ways to compare the rankings

The [matched comparison](run/comparison.csv) uses 798 videos in both conditions. The difference in correct predictions between final-frame and eight-frame classifiers is +21 when familiar and −42 when unfamiliar. We divide each margin by 2,394 to get the difference in accuracy. Excluding each of ten groups in turn from scoring leaves the direction unchanged in both conditions. Leaving out group 8 reduces the familiar margin to one decision out of 2,154. Training seed 0 favors eight frames in both conditions. Seeds 1 and 2 favor different models in the two conditions. This comparison was exploratory.

In a separate comparison, the first two models trade places when the public combined score is replaced with the clean ten-group average. The eight-frame averaging model wins six of ten clean groups. Its margin on one group, number 5 in the zero-based tables, is 10.42 points, enough to swing the overall mean. Without that group the single-frame model leads by about 0.19 points. Treat this as a sign that the rank is fragile. The two-model ordering is a descriptive comparison, separate from the prespecified paired exposure question.

DESIGN.md records the original local plan. SUPPLEMENT.md identifies follow-up analyses. All results are limited to the input revisions, models, and evaluation rules described here.
