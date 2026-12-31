# When did the cube settle?

Nightbench · 22 December 2026 · Baseline for [Ground Any Moment](https://groundanymoment.github.io/)

**December 27 update:** GAM inference completed. [NB-014](../../evidence/gam/README.md) and the [full Rumi study](https://github.com/H-Brian/rumi-research/tree/d44ffde39a895358dae1e3e6d3c5270c9859e60c/studies/gam-robot-timing) report the paired follow-up: 22/22 absent-event alerts in every setting; RGB 2/22. Stop this judge experiment under the frozen gate. The December 22 results below are historical controls, not GAM outcomes or independent physical validation.

**Use earlier footage.** In saved [SO-101 bowl scores](../review_timing/) the placement cue was already positive at the first sample of the final four seconds in 40 of 44 recorded successes. Only one turned positive later, three never did, and no recorded failure (23) turned positive. This is a recount of a visual heuristic, not independent event labels. Obtain continuous footage before comparing onset times.

**Check height.** We replayed [128 drops](../bin_checks/) per engine at 480 Hz. Using ideal overhead center tracking, estimated placement began more than 100 ms early in 26 of 90 matched MuJoCo events and 29 of 85 matched Bullet events. Adding height reduced both counts to zero. Median absolute timing error fell from 42 to 33 ms and 50 to 33 ms respectively. Both methods missed zero reference events and reported four extra events in Bullet and zero in MuJoCo. Zero early errors beyond this threshold does not imply perfect timing.

These are projected coordinates from physics, without camera images, occlusion, or tracking errors. Paired uses height for both motion and floor proximity. Both heuristics require a center within bounds and at most 1 mm change per axis per sample for 200 ms. The separate reference uses full oriented containment, floor gap, and velocity from the same simulator. It uses the first stable interval, unlike the earlier endpoint test. All methods backdate onset by 200 ms from confirmation. No live stopping claims. No grasp or release is simulated.

Run python pilot.py here with the [bin study dependencies](../bin_checks/). Output timing.csv uses zero-based 60 Hz indices starting at 1/60 second, with -1 for absent. See summary.txt. For the future model comparison, freeze the query and checkpoint, independently review complete attempts including failures, and report misses, false events, matched timing error, and compute. Keep real footage separate from projected controls.
