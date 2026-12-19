# Does the simulator change the score?

We trained a small controller to push a cube toward a target on a tabletop. A round fingertip moves horizontally. Both simulators receive the same positions at the beginning and use the same trained weights throughout. The controller receives the true positions in each world after each move. If the cube slips in one world, the very next command can differ.

The primary fit succeeded in **96 of 256 layouts in MuJoCo (37.5%) and 79 in Bullet (30.9%)**. The verdict flipped for 35 layouts. There were 26 hits unique to MuJoCo, 9 unique to Bullet, 70 common hits and 151 common misses. In one matched layout, number 8, the cube finished 0.37 mm from the goal in MuJoCo and 30.20 mm away in Bullet.

| Matched starts | MuJoCo hits | Bullet hits | Bullet minus MuJoCo |
|---|---:|---:|---:|
| Primary, within 20 mm | 96 | 79 | −6.64 points |
| Same paths, within 10 mm | 62 | 17 | −17.58 points |
| Same paths, within 30 mm | 127 | 130 | +1.17 points |
| Twice as many physics steps | 92 | 81 | −4.30 points |
| Four times as many steps, exploratory | 96 | 73 | −8.98 points |
| Box-shaped tabletop, exploratory | 95 | 83 | −4.69 points |
| Second fit | 184 | 138 | −17.97 points |
| Third fit | 168 | 128 | −15.62 points |
| Reference controller | 183 | 115 | −26.56 points |
| Stationary fingertip | 0 | 0 | 0 points |

The primary 95% paired interval runs from −10.94 to −2.34 percentage points. It resamples 256 entire layouts with replacement 10,000 times. It conditions on the frozen fit and engine settings. The median gap between the two final cube positions was 11.58 mm. Averaging across training starts or success thresholds would hide substantial differences.

## How to read the result

* A simulator can change which trials count as successful. Here a move from 20 to 30 mm tolerance largely erased the difference in overall success rates. Even then 33 of 256 individual verdicts differed.
* We also found contact penetration. Under the primary setup, 233 of 256 Bullet trials ended with the cube center below 19 mm above the plane. Its half-height is 20 mm. No such trials occurred in MuJoCo or in either engine at 480 Hz. The original 20 mm score includes all trials and ignores height. The [contact checks](CONTACT.md) were added after discovering this. Neither switching to a finite tabletop nor running at 960 Hz produced any low-height flags. The score gap persisted and varied non-monotonically with timestep. These checks do not identify a single cause for the gap.
* These results describe two concrete implementations of a synthetic task. No hardware experiment establishes which simulator is closer to reality. The controller has direct access to object positions and sends velocities to an idealized pusher. This is a simpler task than controlling the joints of an xArm or an SO-101 from a camera.
* The raw trials also show substantial variation between trained models. Every row reuses the same 256 starts. Treat differences across models as a check on sensitivity.

## Controls and implementation

[DESIGN.md](DESIGN.md) records the initial local plan. Each demonstration for the cross-engine policy is a state and analytic command sampled outside the simulators. We generated 22,000 examples per training seed. A single hidden layer of 96 random tanh features plus a linear path is trained by ridge regression on the output weights. The fitted map predicts two planar velocities in a goal-aligned frame. Both engines receive the same saved weight file for each fit and use an identical action function capped at 0.17 m/s. The model never sees simulator identity. The first commands match exactly in all pairs. The first 16 primary layouts repeated exactly in each engine here.

The fully dynamic cube has six degrees of freedom. The end effector is a 2 kg sphere with position and velocity imposed anew at the start of each physics step. It can react within that step. Both scenes use a free box of the same mass and dimensions, a horizontal plane, the same gravity and initial scene, no rolling friction, and a 50-iteration solver budget. The nominal contact friction target is 0.45. MuJoCo uses 0.45 per geometry and an elliptic cone. Bullet uses the square root on each body to target the same pair value and enables cone friction. Collision shapes, contact tolerances, solver equations and integration details still differ. Timesteps, success radius and the support geometry are distinct variables. No simulator-specific controller tuning took place.

## Selecting the top quarter on a second task

This separate follow-up uses only MuJoCo. We generated 640 fresh teacher trajectories and trained a second family of imitation policies on their recorded state-action pairs. Each fit saw 25,600 rows, with the 160-example subsets repeated four times. Every condition used a single regularized solve. All use the same analytic controller as the source of the demonstrations and the same fixed 256 test layouts as the earlier experiment. [SELECTION.md](SELECTION.md) records the comparison and the extra check.

| Training demonstrations | Hits per fit out of 256 | Combined hits out of 768 |
|---|---|---|
| All 640 | 184, 180, 189 | 553 (72.0%) |
| Best 160 by final distance | 188, 196, 226 | 610 (79.4%) |
| Random 160 | 177, 182, 179 | 538 (70.1%) |
| 160 initially nearest the target | 44, 111, 157 | 312 (40.6%) |
| 160 matched by initial distance | 190, 178, 168 | 536 (69.8%) |

The best quarter beat the full pool in all three fits, by 4, 16 and 37 hits. The pooled change was +7.42 points. A 95% paired interval from resampling the 256 test layouts, keeping all seeds together, was +4.17 to +10.81 points. This addresses uncertainty over layouts for the chosen fits. The source pool was fixed and there were just three model seeds. The selected demonstrations started 134 mm from target on average versus 154 mm across all training episodes. As an exploratory control, we drew a random quarter per seed with the same mix of starting distances in 16 bands. It averaged 134.08 mm from the target. The best quarter finished 9.64 points ahead of this control overall (paired 95% interval +6.38 to +13.02 points), although the matched control won by two hits on the first fit. Matching on starting distance leaves other possible differences between the samples.

## Reproduce

From this folder, verify both sets of saved outcomes offline with Python 3.11 or 3.12. These two commands use the standard library only. They check matched starts, model file digests, selected episode IDs, recomputed planar scores and the saved summaries.

```sh
python check.py
python check_selection.py
```

To run the simulators, start in a fresh Linux x86-64 environment with CPython 3.11. For fast spot checks, replay the first four layouts representing both misses, both hits and the two possible disagreements.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py primary 0 2 8 31
```

For all 4,096 cross-engine evaluation trials, including controls and exploratory tests, run the following commands. Add `--refit` to the first command to train the three controllers again. Without that flag it reuses the three frozen weight files, making the engine comparison less sensitive to numerical libraries. Simulators and linear algebra can behave differently across platforms.

```sh
python experiment.py repeat --jobs 2
python check.py repeat --write
```

For the separate selection experiment, regenerate all 640 demonstrations, fit 15 controllers and evaluate 3,840 rollouts.

```sh
python select_demo.py new-selection --jobs 2
python check_selection.py new-selection --write
```

The files in `results/` and `selection/` contain all measured outcomes and fitted weights in CSV and JSON. Trial coordinates and distances are metres, times are seconds and yaw angles are radians. Geometry and starts are generated by the scripts. There are no third-party models or raw datasets to fetch.
