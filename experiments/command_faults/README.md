# Did the command freeze, or did the arm pause?

**23 December 2026 · Leave the diagnostic unchanged.** Five identical updates caught every planted command freeze and flagged every designed pause. Checking whether the recorded arm kept moving helped, but no emerging detector passed our [advance rule](PLAN.md). The most striking result was a timing shortcut. A detector can recognize the sudden jump into a delay while missing the same delay once it persists.

## A paired test on SO-101 data

We scored 96 clips from 35 held-out source recordings, each with an untouched interval and matched variants. Each test interval lasted 24 frames at 30 Hz. All faults are edits to data in memory. No robot was driven. Counts below are intervals with at least one alert, using the primary seed. A lower number is better in the final three columns.

| Rule | Freeze /96 | 3 frames late /96 | 8 frames late /96 | Unchanged /96 | Designed pause /96 | Export padding /76 |
|---|---:|---:|---:|---:|---:|---:|
| Five repeats |96|5|2|2|96|76|
| Calibrated repeats |2|1|1|1|2|4|
| Five repeats plus motion |95|2|0|1|2|5|
| Lag comparison |94|20|91|4|3|4|
| Tracking error |70|0|7|2|0|0|
| ROCKAD |42|67|85|2|2|3|
| RandomAD-inspired |80|54|56|2|1|0|

A repeated command while the arm is moving is a useful review cue. That rule still fired on 5/76 padded tails because its lookback can include approach motion. The lag rule missed the 5% control limit by one padded clip (4/76). This small sample cannot establish a reliable operating point. A logged pause in which both streams freeze is indistinguishable here from a deliberate hold with the same values.

**Time to first alert.** Among detections, median offsets in frames for freeze, short delay, and long delay were 11.5, 0, 0 for ROCKAD and 13.5, 6, 7 for the adaptation. The lag baseline took 5, 9.5, 2. Multiply by 33.3 ms per frame. Zero means the first altered sample. These offsets exclude misses and computation time. The main table counts alerts even on intervals where unchanged replay also triggered. Excluding those intervals leaves 41, 66, 84 incremental ROCKAD hits and 78, 52, 55 for the adaptation. Untouched alerts are a review burden estimate. Natural faults have no independent labels here.

## Does the detector see a delay or a jump?

We noticed 82 of the 85 long-delay ROCKAD hits occurred at onset. In a **post-hoc** check, we kept every scored sample identical and also delayed the preceding history, so the onset fell outside the detectors' lookback. We kept calibration and scoring fixed.

| Rule | 100 ms abrupt → ongoing | 267 ms abrupt → ongoing |
|---|---:|---:|
| ROCKAD |67 → 0|85 → 4|
| RandomAD-inspired |54 → 11|56 → 49|
| Lag comparison |20 → 21|91 → 91|

Each cell compares two sets of 96 matched windows. The result is consistent with sensitivity to the splice. It does not establish how the system would behave under real packet loss. For a builder checking a suspected constant time offset, compare multiple lag hypotheses and inspect physical timing evidence before discarding a recording.

## Protocol and reuse

- [Protocol](PLAN.md) written locally before evaluation, published with results. Main tests use one uniform location per eligible clip and fixed seed 20261223. Neither sensitivity seed passed either. [Full results](results.csv) include first-alert histograms and per-export counts. [History control](steady.csv) includes paired disagreements.
- [Pinned files](../../examples/continuity.json) 4 and 5 are separate SO-101 pick/place exports. Entry 10 is the [cube into mug](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1) collection. Check SHA-256, row counts, timestamp spacing, IDs, publisher intervals, and all 50 duplicated state/action rows per mug tail. Keep clips with at least 64 nonpadding frames. Fit/calibrate/test clip counts were 8/6/10 for each pick/place set and 44/33/76 for mug. Models and thresholds are separate per export. Group by publisher parent as in [prior work](../motion_index/SO101.md). Repeated seeds share clips. Possible cross-release reuse and shared operators limit generalization. At review, pinned Hub metadata declared Apache-2.0 for mug and supplied no license field for 4 or 5. No recordings redistributed.
- Alter all action coordinates while keeping state intact for faults. Replay old actions from the original unedited stream. Designed pauses copy the preceding state and command together. Publisher padding is known artificial repetition. Neither control represents independently observed human intent. Injections do not model closed-loop responses. We sample single intervals, not entire runs or false alarms per hour.
- Per export and method take the largest higher-interpolated 95th percentile of per-interval peak scores across available calibration control types. Require strict exceedance. Six controls in each small pick/place calibration set make these maxima. Five repeats is a fixed comparator. Tracking averages four frames of RMS command minus state error. Lag measures the improvement from comparing current commands against states one to eight frames older over those four frames. Moving repeat requires five equal updates and scores state movement over five frames. Repeats are counted within the supplied history.
- Both model inputs are trailing 16-frame windows of four signals, each RMS over joints, covering state change, command change, their difference, and command minus state. Scale by training standard deviation. Fit on unaltered windows sampled every eight frames. Score each frame with history only. A perturbation check changes the last 12 samples and tests that earlier scores stay fixed.
- [aeon 1.6.0 ROCKAD](https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.anomaly_detection.collection.ROCKAD.html) is the actual [BSD-3-Clause](https://github.com/aeon-toolkit/aeon/blob/main/LICENSE) library implementation of a [2023 method](https://doi.org/10.1007/978-3-031-30047-9_33), applied to trailing windows. Three bags, 64 random kernels, five neighbors, no power transform or per-window normalization. Constant-channel warnings are expected on holds.
- [Xi and Lin, RandomAD, ECML PKDD 2025](https://mlanthology.org/ecmlpkdd/2025/xi2025ecmlpkdd-randomad/) motivated our **independent adaptation**. We found no explicit reuse license via GitHub on the [author repository](https://github.com/Jackxiini/RandomAD). We used the paper's ideas only. There are 84 length-nine filters with three weights of 2 and six of −1. Seed 812 assigns signal channels and training quantile biases. Keep 42 by mean mutual information minus 0.1 times entropy of positive-count features. Score mean distance to five neighbors in positive-fraction space. We use one scale, unit dilation, and valid convolutions, omit retrospective filtering, and use joint summaries. No pretrained weights or upstream RandomAD code. This does not benchmark the full original algorithm.
- Prior work includes [LeRobot Doctor](https://github.com/jashshah999/lerobot-doctor) frozen-action checks and [industrial robot joint anomaly research](https://doi.org/10.1016/j.jmsy.2024.06.006). Our contribution is the paired controls on these specific exports. No novelty or comparative claim against either project.

## Reproduce

Run here in a fresh Python 3.12 environment with network access to the public pins. The script keeps downloaded inputs in an ignored local cache. Thresholds are reported to six decimal places and applied at full precision. Small floating point differences are possible.

```sh
python -m pip install -r requirements.txt
sh run.sh > replay.csv
sh run.sh steady.py > history.csv
diff results.csv replay.csv
diff steady.csv history.csv
python check.py
```

On a single-thread CPU configuration (AMD EPYC 9V74), the first cached primary and sensitivity run took 44 seconds including startup and compilation. A separate warm timing inside that run for 13,344 primary frame scores took about 0.012 s for all simple rules together, 0.99 s for the adaptation, and 4.75 s for ROCKAD. These are batched wall times including feature construction, excluding fitting and I/O. Replays reproduced alert counts and delay histograms. No live safety or controller use.
