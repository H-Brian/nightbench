# Does repairing a command offset help a model learn?

**Yes in this offline test.** A 100 ms delay in training labels more than doubled command prediction error on unchanged SO-101 clips. Estimating and reversing the shift before fitting brought error back within 1.5% of the original for all three learners. We measured imitation error. Whether a robot picks up more cubes remains open.

| Model | Original | 100 ms late | 267 ms late | Mixed offsets | After estimated correction |
|---|---:|---:|---:|---:|---:|
| Joint history ridge |0.579|1.444|3.335|0.737|0.579|
| Joint history + image ridge |0.599|1.445|3.324|1.326|0.608|
| Ten nearest neighbors |0.473|1.336|3.172|1.449|0.475|

Lower is better. Mean absolute error averages the six raw command coordinates and frames within each source, then weights all 30 sources equally. These are dataset units. Correction improved the error on all 30 held-out sources in each shifted condition. The five folds share training examples. The 30 results are not independent replications.

## Why the corrected column repeats

Use the [previous timing study](SYNC.md) and its fixed −3 frame reference from parents 0–19. Assume the joint clock is trusted. For each training clip, compare joint and command speed correlations for candidate shifts from −10 to 10 frames. At 30 Hz, move the action labels by ±3 or ±8 frames, or assign a balanced mixture of these four shifts and zero across parents with seed 42. Score only a common interior. Every test label remains unchanged.

The estimator found the exact relative offset on 71 of 76 clips in each uniform condition. A constant shift translates the correlation peak. The same five clips retained the same one-frame residual, explaining identical corrected errors. The earlier timing study already examined these clips. This is a controlled downstream test, not independent validation of the estimator.

**Cost of unnecessary repairs.** Running correction on the untouched export raised error by 0.12%, 1.49%, and 0.58% respectively. A post-hoc rule ignoring estimated changes of one frame or less left all untouched clips intact and preserved the gains at the larger offsets tested. Validate on a separate recording setup before recommending that rule. It cannot fix genuine one-frame shifts.

## Protocol

Use 76 clips of at least 100 nonpadding frames from parents 20–49. Five contiguous folds each hold out six whole parents. Exclude 20 frames per edge to avoid rolled samples. Across folds 14,784 test frames remain. Inputs are current joint positions and differences from one, three, and six frames earlier. The visual variant adds 48 grayscale block means from the current front view. Standardize from training inputs only. Predict action minus current state using ridge with penalty 10 or uniform ten-neighbor regression. The implementation solves all label variants as independent output columns with shared input features. No test command enters fitting or feature construction.

Only command timing was corrupted. Unknown clock errors, drift, physical latency, camera offsets, and closed-loop task performance require separate checks. Keep original files and treat detected offsets as review suggestions.

## Reproduce

Follow [SYNC.md](SYNC.md) for pinned downloads and grayscale decoding. Use Python 3.12 with NumPy 2.3.5, PyArrow 25.0.1, and scikit-learn 1.8.0. Run here.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python learning.py > replay.csv
diff learning.csv replay.csv
python learning.py --guard > guarded.csv
diff guard.csv guarded.csv
python summary.py
python summary.py guard.csv
```

[Fold results](learning.csv) · [Exploratory rule](guard.csv)
