## Exploratory check on the exact original test IDs

Added after seeing the first seed-42 logistic scores. Prioritize assignment to test, then validation, then training. This leaves 154 unique test videos, 138 validation, and 508 training. Retain the two original presentations of each eligible training example. Fill the 264 removed training positions by drawing without replacement from the 508 videos within the exact same label × length stratum, giving some videos a third appearance. Draw once per training seed with seed 20261219 plus the model seed. Report accuracy both on the original 160 entries and on the 154 unique videos. This changes the diversity of training and validation data, so use the paired experiment to assess exposure independently.

## Training and assignment sensitivity

Added after observing the original 798-video logistic result. Rerun that paired design for the single-frame classifier using three additional partition and initialization pairs (20261220/3, 20261221/4, 20261222/5). Also measure the final epoch before restoring the model chosen by validation F1. Each pair is one sensitivity run on the same underlying data. Do not pool these with the main estimate.

## Late frame pooling

As a secondary diagnostic, substitute the final eight input frames for the evenly spaced eight in the averaging model. Keep model, fit, and evaluation settings fixed. This is a new comparison, separate from the original temporal transformer.

## Exploratory comparison of the two original baselines

After the main paired results, compare the ordering of the two baseline models separately on familiar and unfamiliar predictions. Use the same (clip, seed) keys throughout. Report both directions, each seed separately, and the pooled counts after omitting each test group from scoring in turn. Keep all training fits fixed. These are descriptive checks. No additional training or independent observations are implied. See [the comparison script](compare.py) and [results](run/comparison.csv).
