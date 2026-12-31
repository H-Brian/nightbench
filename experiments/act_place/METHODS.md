# SO-101 ACT placement protocol and reproduction

See the [decision rule](PLAN.md), [paired results](trials.csv), and [clock ablation](without_clock.csv). These are fresh simulated attempts. The entered timing shifts are known by construction. The training procedure has no success label as input.

## Reuse and dependencies

- [SO-101 Nexus 0.9.1](https://pypi.org/project/so101-nexus/0.9.1/) with MuJoCo 3.17.0 and the prior [pickup controller](../pickup_handoffs/bench.py). This extends the Nexus pick environment with a prescribed transport, release, and withdrawal and a separate scorer. It is a custom task.
- The [50 public simulated pickup demonstrations by John Sutor](https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/tree/cec436ea9b8d585769331aeb5d25ff062767164b) supply the reference controller. Use the existing [pinned reader](../pickup_handoffs/source.py). The policy is trained on new simulations. No images or weights from the collection are used.
- [LeRobot ACT source](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/policies/act/modeling_act.py#L261) at a verified SHA-256. Following [the ACT budget study](../act_budget/), load the upstream ACT module and supporting layers directly. This time enable its conditional variational encoder. We supply the training loop, normalization, and chunk execution. The configuration is smaller than stock LeRobot defaults. No image backbone or policy wrapper.

## Task

The reference controller maps the initial cube location to a pickup using locally weighted polynomial regression over the source commands aligned at jaw closure. After 211 actions, turn the base with a smooth 70-step rotation of 0.48–0.68 radians. Reverse part of the lift with the jaws closed, open for 25 steps, then retreat. The goal rotates the initial cube center around the arm base by the requested angle. Start and goal are more than 65 mm apart. The red cube, table, and arm use fixed colors. The controller clips targets to joint bounds. Every episode has 400 actions, four MuJoCo substeps per action, 50 Hz control, eight seconds total.

A **lift** requires the cube center to rise more than 40 mm with opposing contacts as checked by Nexus. A **carry** requires opposing contacts more than 20 mm above the starting height within 40 mm horizontally of the goal. A **placement** requires both events and all of the final 15 samples within 30 mm horizontally and 5 mm vertically of the intended resting center, without a grasp and with the jaw joint above 0.35 rad. The time windows require presence of both events and do not enforce their relative order. No reward model or early termination decides success.

## Timing and training

All 90 reference rollouts from 5100–5189 passed. The first ten calibrate the natural offset between measured joint changes and joint target changes. Estimate lag by minimizing the mean squared discrepancy of six first differences over interior steps 36–363 and candidate offsets −16 to +16. Subtract the median calibration offset (−1). This simulation has a highly consistent response time. Real servos under load may differ.

Alter commands only. The common observation and action arrays have shape 80 × 400 × 6. Positive shifts mean late commands. Repeat the nearest endpoint where data would be missing. Apply the inverse estimated shift with that same boundary treatment. We never replace missing edges from privileged original values. At ±5 frames this leaves 400 of 32,000 action rows different. The balanced mixture assigns 16 demonstrations each to −12, −5, 0, 5, and 12 frames with shuffle seed 20261223. After repair 544 edge rows still differ. The estimator recovers all 80 imposed offsets in each regime. The control with no shift needs no second training run because its repaired labels are identical. No test observations or scores determine timing.

The ACT input consists of six current joint positions, initial cube radius and angle, requested turn, and a clock with six sine and cosine pairs. Standardize the joint and task values across training examples. Add noise of standard deviation 0.04 in standardized joint units during training. One layer each in the encoder, decoder, and VAE encoder, 64 hidden units, 128 feedforward units, four heads, latent size eight, no dropout. Fit normalized six-axis joint-position targets with L1 loss plus ten times the KL term. Sample 64 ten-action chunks per update. AdamW with cosine learning rate from 0.0015 to 0.0001 and gradient clipping at norm one. Match the random seed across training conditions. Execute the complete predicted chunk with zero latent input, then use fresh joint feedback every 200 ms. The policy has access to the initial object geometry, with no live object tracking.

The exploratory ablation sets all 13 clock inputs to zero during training and inference while retaining the same architecture, features otherwise, seeds, and simulation. It was added after the first clocked seed. A fresh worker process inherits the zeroed array via Linux fork.

## Run on Linux

Use a fresh checkout of this repository. From this directory in a Python 3.12 environment, with public network access for the initial downloads, run the commands below. The experiment writes local cache files, model weights, and logs. Use an empty no_clock directory for a fresh ablation since that runner resumes completed CSVs. No GPU is required.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python fetch.py
python task.py
python checks.py
python run.py 7
python report.py --collect
python no_clock.py 5
python report.py --ablation --collect
python large.py 6
python report.py --large --collect
python replay.py
python chart.py > replay.svg
```

Lower the worker count for smaller machines. Torch and MuJoCo numerical differences can change individual contacts. For a quick recount without simulation, run `python report.py` and `python report.py --ablation` with the published tables. Set `--collect` only to replace the corresponding table from local runs.

[Large offsets](magnitude.csv) were added after seeing the original clocked runs. They reuse the same 96 starts, 80 demonstrations, and three model seeds with ±12 frames (240 ms, close to the 250 ms push test at a different control rate). Run `python report.py --large` for their counts. CSV mode names encode delays in frames, with negative numbers for early commands. The prefix `fix_` means estimated repair. Final distance in millimeters is horizontal only. The illustration uses every fourth sample from fresh rollouts of the saved weights and verifies each outcome against its original row.
