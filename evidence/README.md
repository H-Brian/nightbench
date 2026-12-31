# What changes a robot’s score?

**Start with a decision.** Which examples should you keep? How much should you trust a test? What happens if you change the software? Each finding below links to the experiment or source check, with its assumptions and limitations.

## Try it in a minute

A controller is a program that chooses how to move. We gave one controller the same 256 starting positions in two simulators and asked it to push a cube. **How close should it have to get?** At 20 mm, MuJoCo recorded 96 successes and Bullet recorded 79. At 30 mm they were nearly tied at 127 and 130. Even then, they disagreed about which attempts succeeded on 33 starts.

From the repository root, run this with Python 3.11 or newer. You only need the standard library. Change the numbers to try other distances in millimeters.

```sh
cd evidence
python engines/score.py 10 20 30 --layout 8 --flips
```

Look at layout 8. The cube finished **0.37 mm** from the goal in one simulator and **30.20 mm** away in the other. The command measures saved positions. To run both simulators yourself, follow the [replay instructions](engines/README.md#reproduce). The cube sometimes sank into the simulated surface. We also tested a different tabletop and smaller time steps. Neither simulator was compared with a physical robot.

## Which examples should I train on?

| Finding | What happened | What to try |
| --- | --- | --- |
| [NB-007 · xArm push](xarm/README.md) | Using the best quarter beat using all examples by 21.5 percentage points. The gap fell to 6.5 points against a sample from the same recording stages. | Compare a filter against a simple sample from early and late training. |
| [NB-008 · A second pushing task](engines/README.md#selecting-the-top-quarter-on-a-second-task) | A different controller hit the target 610 times out of 768 with the best quarter and 553 times with all examples. | Test whether the advantage survives a change of task and a change of model. |
| [NB-010 · Sorting cans](sources/README.md#paired-can-attempts) | Tiny rounding differences hid 16 of 100 repeated starting scenes. The two attempts from each scene had different outcomes. | Keep each pair together when testing on new scenes. Preserve both attempts. |

## Can I trust my evaluation?

| Finding | What happened | What to try |
| --- | --- | --- |
| [NB-004 · Recognizing familiar videos](leakage/README.md) | Practicing with copies of the test videos helped both classifiers. The [earlier xArm ranking reversal](https://github.com/H-Brian/nightbench/tree/ae1e8494bfa8208b10a908043cffdf05fd990856/studies/xarm-video) did not recur on PushT. | Hold out complete recordings and check the labels as well as the images. |
| [NB-005 · Input ranges](scaling/README.md) | In one collection, 1,097 of 2,759 test frames had values outside the training range. | Calculate the range on training examples alone. |
| [NB-006 · Predicting commands](scaling/README.md#prediction-test) | Using test examples to set minimum and maximum values moved average prediction error by less than 0.32% in either direction across five rotating test groups in each of four collections. | Check more than one choice of test examples. |
| [NB-009 · Scaling and pushing](xarm/README.md) | Two ways of choosing the input scale each gave 298 hits in 800 simulation trials. The wins changed hands on 50 trials. | Look at which attempts change alongside the total score. |

## Did the setup change?

| Finding | What happened | What to try |
| --- | --- | --- |
| [NB-001 · FastWAM settings](sources/README.md) | One model package adjusted the same pixel values twice. | Check both the image settings and the numbers shipped with the model. |
| [NB-002 · Published LIBERO results](sources/README.md) | A switch between MuJoCo versions moved a bowl before the robot acted. A published test went from 47 to 35 successes in 50 starts. | Save the simulator version and inspect the scene after reset. |
| [NB-003 · Two simulators](engines/README.md) | The same controller got a different verdict on 35 of 256 starts at the 20 mm threshold. | Try more than one success threshold and compare the same starts. |

## Does the advice travel?

Research can suggest a practical comparison. [DataMIL](https://arxiv.org/abs/2505.09603) studies how to choose training examples for robot imitation. Our pushing tests use a simpler ranking by recorded score or final distance. They do not implement DataMIL. [Robomimic](https://arxiv.org/abs/2108.03298) lets us ask related questions with other tasks and data formats.

The [Stanford Can Paired check](sources/README.md#paired-can-attempts) uses a dataset outside the LeRobot format. Next we want to compare training on all examples, the highest-scoring quarter, a random quarter, and a quarter matched by the stage at which the examples were collected, if that information can be verified. [Robomimic Lift](https://robomimic.github.io/docs/v0.3/datasets/robomimic_v0.1.html) would change the task from pushing to grasping and lifting. Keep the training budget equal and measure actual lifts on the same fresh simulated starts. That training comparison is still open.

## Can we trust a completion signal?

| Finding | What happened | What to try |
| --- | --- | --- |
| [NB-011 · Explicit starting seeds](completion/README.md) | Exact first-state matching found 312 same-seed action-identical pairs in a separate ManiSkill comparison. | Keep related starts grouped; do not generalize the tolerance across formats. |
| [NB-012 · Peg upright](completion/README.md) | 727 of 2,008 terminal-positive lift recordings fell outside the alternative direct-axis definition. | Compare the task success rule with the intended geometry and observed follow-up. |
| [NB-013 · Release quality](completion/README.md) | Three Exylos episodes with positive terminal flags have negative episode annotations and a drop-from-height annotation. | Specify both terminal placement and intended release quality. |
| [NB-014 · Absent robot events](gam/README.md) | GAM triggered on all 22 absent-event queries in four configurations; RGB triggered on two. | Test negative controls and retain simpler review cues. |
| [NB-015 · Relative drop motion](gripper-drop/README.md) | Relative motion alerted during 20/24 falls and 0/24 negatives in each of two physics backends; four shared occlusion/distractor misses. | Advance to missing-observation controls, not automated stop. |
| [NB-016 · Two gripper markers](two-gripper-markers/README.md) | With one marker briefly hidden and a small distractor, a backup raised detections from 0/32 to 32/32 per backend. With similar objects, all 64 outcomes were unknown. | Count unknowns and check timing on recorded footage. |

[Full exploratory study](https://github.com/H-Brian/rumi-research/tree/809bc8b5d75a43cfa059f644bb23d70e80d2a0ff/studies/completion-audit) includes an engineered release test and a negative near-copy comparison. It does not establish safe real-world stopping.

## How should the arm support a load?

[NB-017 · B601 controller](b601-controller/README.md) compares two ways to compensate for weight in simulation. Increasing support late in the move reduced sideways drift on 36/36 lifts and 23/36 lowerings. With a 20% weight underestimate, lowering missed the planned improvement. Keep full compensation as the default and check lifts separately on another arm model.

## Can a side camera prevent a jam?

[NB-018 · Camera clearance](camera-clearance/README.md) compares two visible marks with a fixed line. When a simulated camera tilted up half a degree, the marks avoided 44 jams but skipped six useful pushes. A separate check found that MuJoCo and Bullet disagreed on all 15 exact fits.

## Check the records

Run these commands inside `evidence`. The first four work offline using Python 3.11 or newer and the standard library.

```sh
python registry/registry.py list
python registry/registry.py show NB-007
python registry/registry.py check
python verify_all.py --standard-only
```

For the xArm uncertainty estimates, install NumPy 2.3.5 in a fresh Python 3.12 environment and run `python verify_all.py`. Run `python sources/watch.py --live` to check twelve public model and dataset revisions. The [watcher](sources/README.md#check-upstream-revisions) identifies what needs review. A changed file alone cannot overturn a result.

The [CSV](registry/findings.csv), [JSON](registry/findings.json), and [SQLite database](registry/registry.sqlite3) contain the same findings. The [registry guide](registry/README.md) explains how to add a record and preserve corrections. NB-001 checks settings, NB-002 recounts published results, and NB-005 and NB-010–NB-013 inspect source data. The other records describe model training or simulation. Recounting saved outcomes is a quick check. Repeating the underlying experiment requires the individual study instructions.

All studies here use recordings or simulation. None establishes physical robot performance. Raw datasets and pretrained vision weights stay with their publishers.

## Suggest a test

Open a [GitHub issue](https://github.com/H-Brian/nightbench/issues/new) with the decision you are trying to make, a public source or version, what you changed, and the outcome you would count as success. For a correction, include the finding ID and the steps that produced a different result. Leave out credentials and private recordings.
