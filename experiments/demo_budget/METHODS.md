# How to repeat the training budget pilot

The [initial plan](PLAN.md) specifies the comparison. Staggering was added while the other jobs were running, before inspecting scores. Use the [existing push code](../../evidence/engines/experiment.py) at Nightbench revision 084d985957548e832fed6c0966d513b030636a05 or its unchanged equivalent. Python 3.11.18, NumPy 1.26.4, and MuJoCo 3.3.7 on Linux. Run in this folder.

```sh
python -m unittest test_budget
python train.py
python stagger.py
python report.py
```

Training regenerates trials.csv and phase.csv. Each row records the training seed, selection rule, retained frames per demonstration, evaluation layout, and final distance in millimeters. Use report.py alone with both CSVs to recount. The pooled counts use 384 trials per condition, from three fits on the same 128 layouts. The 95% intervals resample paired layouts 10,000 times after averaging the three fit differences. They describe sensitivity to layouts conditional on these fits. They do not capture all training variation. No multiple-testing adjustment.

Each fit gets 128 complete two-second teacher attempts, including failures. The analytic teacher acts on exact planar positions. We project the pusher, cube, and goal to one bright pixel each in separate RGB channels of a 128 × 128 overhead map (5 mm per pixel). This deliberately simple visual encoding ignores occlusion and orientation. The policy reads marker positions and learns forward and lateral velocity from distance, setback, and lateral offset in goal coordinates. It has no memory. Frozen random tanh features plus linear terms feed a ridge regression with the same average-loss penalty. This measures how thinning training pairs changes closed-loop behavior. No natural camera images, video encoder, or online memory compression were tested.

Uniform keeps evenly spaced times including both ends. Random samples without replacement within each demonstration. Novelty keeps both ends and fills the remaining slots by distance from the preceding history of smoothed coordinate distributions, adapting the [previous pilot](../frame_budget/). It needs the entire trajectory during selection. At two frames it is identical to uniform. Phase takes every nth frame starting at the demonstration number modulo n. For two samples the offsets cover 0–19, each paired with the sample one second later. Each kept image retains its original instantaneous command. No actions are combined.

All policies receive new observations at 20 Hz and drive the same 240 Hz MuJoCo dynamics for 40 steps. Success depends on final distance, even if the cube crossed the target earlier. No changes to inference rate or evaluation budget. Retained pair counts are not measurements of bytes, training speed, or hardware savings.

## Fresh comparison after inspecting the main table

The apparent improvement with 95% removal motivated a second test of all three two-frame schedules against full training. Keep the model, training size, and threshold fixed. Use six fresh fits (101–106) and 64 fresh layouts (91822). Do not pool with the original comparison. Run python repeat.py then python report.py --repeat. For either report, raw CSVs from a local run take precedence over the bundled gzip copies. The original 128-layout bootstrap becomes a 64-layout bootstrap here, still paired. Each condition again has 384 trials. Only the two-frame comparison received this additional check.

The study contains 6,144 original and 1,536 follow-up policy trials, plus demonstration collection. Fits share starts and training examples within a seed. The reference teacher, physics settings, and observations remain the same across the two batches.
