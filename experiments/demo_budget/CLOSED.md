# Can timing correction rescue a push?

**Sometimes.** At 100 ms late, repairing training commands lifted simulated completion from 403 to 522 successes in 768 matched starts. At 250 ms late the two batches disagreed. A timing warning should prompt a paired task test before editing a dataset.

| Command timing during training | Uncorrected | Corrected using 1 mm feedback | Corrected using 5 mm feedback |
|---|---:|---:|---:|
| 250 ms early |239|524|525|
| 100 ms early |403|522|539|
| Original |523|522|528|
| 100 ms late |403|522|522|
| 250 ms late |524|520|528|

Each column uses the same 768 starts per row. At 100 ms late, 194 failures became successes and 75 successes became failures after the 1 mm repair. Even on original logs the repair flipped 31 failures to successes and 32 successes to failures. At 250 ms late, repair changed 293 to 267 successes in the [first batch](primary.txt), then 231 to 253 in the [fresh replication](replication.txt). Do not infer that a larger lag is beneficial. There were only six training seeds. Starts within each seed share policies.

## What was tested

This follows the [offline SO-101 study](../motion_index/LEARNING.md) with a different task and estimator. Reuse the [Cartesian push simulator](../../evidence/engines/experiment.py) and the [demo budget](README.md) training design. Each seed produces 128 teacher demonstrations in MuJoCo. At 20 Hz, re-pair world velocity commands with observations two or five frames earlier or later, extending edge values without wrapping. Positive delay means old commands. Only training labels change.

Estimate each demonstration's shift by minimizing squared disagreement between world velocities and finite differences of pusher position rounded to 1 or 5 mm, searching ±5 frames over a fixed interior. Re-index the logged actions by that estimate. The simulator directly integrates pusher velocity. This makes timing easier to identify than with physical actuators. The offset search includes the injected extremes at its boundaries. No delay labels enter the estimator.

Fit the same 96 random features plus linear terms to the middle 30 observations per demonstration using ridge regularization. Use exact relative simulator state throughout, with the position rounding only for estimating timing. No camera model. Verify known-offset reversal restores the original commands. Identical training targets reuse identical policy rollouts. Each policy observes the evolving state every 50 ms for two seconds at 240 Hz physics. Success requires final cube center within 20 mm of target in the horizontal plane. Test starts use seed + 9000. No live latency or physical robot was tested.

## Reproduce

Run here with Python 3.12, NumPy 2.3.5, and MuJoCo 4.2.0. The first run used seeds 811–813. After observing the late-delay reversal we repeated with 814–816. Aggregates report matched gains and losses relative to the uncorrected row, per-seed completions, and correct offset counts across 384 demonstrations per batch.

```sh
python closed.py > paired.csv
python closed.py --replicate > replication.csv
python outcomes.py paired.csv | diff primary.txt -
python outcomes.py replication.csv | diff replication.txt -
```
