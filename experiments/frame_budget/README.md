# Which moments should a robot reviewer keep?

**Keep evenly spaced samples as the baseline for the upcoming GAM test.** At eight samples per second, chasing the largest movements often skipped the moment the cube finally settled. A novelty score did better than movement but still missed more often than a clock.

We tested an idea from [TimeTD, Liu et al.](https://arxiv.org/abs/2612.03269), which assigns more processing capacity to unusual frames. We adapted its comparison with accumulated history to select whole samples from projected cube positions. This is a CPU proxy. We did not run TimeTD, a video model, or GAM.

## What an eight-sample reviewer could see

Each engine replayed the same 128 [bin releases](../bin_checks/). The [settling reference](../event_timing/) found a 200 ms stable interval in 90 MuJoCo and 85 Bullet runs. For each, we measured how close the nearest retained sample was to the first stable interval's start. A reviewer who knows the true answer chooses that sample. This measures coverage only.

| Selection | MuJoCo mean gap | Bullet mean gap | More than 50 ms away, MuJoCo | More than 50 ms away, Bullet |
|---|---:|---:|---:|---:|
| Evenly spaced |31.1 ms|28.4 ms|5/90|6/85|
| More samples near the start |29.1 ms|28.2 ms|9/90|7/85|
| Biggest movements |88.5 ms|81.2 ms|40/90|34/85|
| Most unusual positions |50.6 ms|42.0 ms|25/90|16/85|

**The budget matters.** At 16 samples, novelty reduced the average gap to 4.4 and 7.3 ms versus 18.3 and 19.6 ms for even spacing. Yet novelty still left one and four gaps over 50 ms. Even spacing left none. At four samples novelty beat even spacing on both metrics, but front-loading had the lowest average gap.

**Timing matters too.** After seeing those results we shifted each successful trace 250 ms later by repeating its opening position and trimming the tail. The eight-sample front-loaded schedule then missed by over 50 ms on 68 and 60 events, versus seven and four with even spacing. These are shifted copies with the original onset shifted too. No additional trials.

**Real recordings could not distinguish the methods.** All four preserved a positive cue on the same 41 of 67 [SO-101 bowl score traces](../review_timing/) across all budgets. Forty were positive at the first sample, which every method keeps. Only one turned positive later. The proxy selects using the very scores being checked, so it demonstrates neither compute savings nor physical timing accuracy.

## Repeat the check

Run `python check.py` here with the standard library to recount [saved choices](samples.csv.gz). The [output](summary.txt) gives event count, mean gap in milliseconds, and count over 50 ms for each engine. Bowl gaps use 200 ms sample units. Run `python run_budget.py` with the [bin study environment](../bin_checks/) to regenerate both CSV files. See the [initial plan](PLAN.md).

All rules retain endpoints. Front-loading squares evenly spaced fractions and uses the nearest unused index. Adaptive rules inspect every sample offline. Motion uses adjacent Euclidean distance. Novelty compares Gaussian-smoothed coordinate histograms with their cumulative mean using Hellinger distance. Grid and smoothing width are 5 mm for ideal rounded xyz coordinates. Bowl margins are clipped to ±1 and scaled by 100. No pixels or model tokens are processed. The bins, bandwidth, and common start time limit generalization. Test full clips with independent event labels before adopting adaptive selection.
