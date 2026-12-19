# SO-101 scaling protocol

Local plan written before computing differences in scales or fitting classifiers here, 19 December 2026. The 40/10 example and range counts in the [Sapien1 analysis](https://sapien1.com/research/lerobot-split-normalization) were known. No external preregistration. This tests the preprocessing mechanism, without asserting that it occurs in any particular LeRobot build or explains any failure report.

## Scope

Use the exact revision of lerobot/svla_so101_pickplace from that analysis if obtainable. Include the complete available columns from three other single-arm collections selected in advance based on metadata and local availability. These are MSSerg/so101-easy-task-v1, MSSerg/so101-figure-shape-placement-v1 and yutammy/pickup_100_vision. Never mix collections. If state/action columns lack matching six-component layouts, total row or episode counts disagree, or whole trajectories repeat, flag the problem before analysis. Do not use camera frames or reward. The cards supply robot labels, not independent verification of the apparatus.

## Comparison

Primary split holds out the last fifth of episode IDs. Secondary analysis rotates the test block through the five contiguous fifths, includes the primary block exactly once, and weights episodes equally. All state/action rows from any episode stay together. Compare per-channel minimum/maximum scaling to [-1, 1] computed on training rows only versus all rows including test, for both input and target. No clipping. Report how many channel limits differ at relative and absolute tolerances of 1e-6. Repeat with mean and population standard deviation for sensitivity.

Predict the six recorded action values at the current time step from the six measured state values at that time. Use the original file units after inverting the target scaling. Train matching 64 × 64 ReLU networks with Adam, learning rate 0.001, batch size 128 and 1,000 updates sampled uniformly from training frames with replacement. For seeds 31, 32, 33, 34 and 35, share each seed's initial network parameters and batches across scaling conditions. No model selection or early stopping.

Primary metric is mean absolute error averaged across action channels and frames within each episode, then episodes, then seeds. Report the paired change (all-data scale minus train-only) and relative change per dataset. A positive change means worse error. Compare against simply returning the measured state where channel layouts match. Fit ordinary least squares with an intercept under both conventions as an affine-invariance check. Show the maximum difference of unscaled predictions, with any rank deficiency flagged. Do not pool raw units across collections. Variation over seeds or blocks is descriptive. This is an offline test of action prediction, not a test of task success or a production robot controller.
