# Which samples should a reviewer keep?

Before scoring, compare 8 of 60 sampled states (primary), plus 4 and 16. Always keep both ends. Use uniform spacing, largest adjacent movement, or a TimeTD-inspired Hellinger distance from accumulated history. Apply the same three rules to the 21 saved bowl margins per recording. Break ties by earlier sample. No training.

For simulated drops use absolute timing error of the nearest retained sample to the first strict stable onset. This is a coverage measure with an oracle reviewer. Count gaps over 50 ms. Compare with front-loaded sampling (quadratic spacing) since the drops start together. For real bowl margins count whether any positive remains, plus nearest retained positive delay when the dense cue first turns positive after the window begins. The latter has only one eligible recording. Stop if a simple schedule matches or beats novelty. All selectors are offline. The dense pass is charged to all adaptive selectors.
