# When should a robot learn from a correction?

Rumi Robotics · Nightbench · SO-101 cube pickup in simulation · December 22, 2026

A robot starts reaching for a cube. Just before the grasp, a second program takes over. When you train a new robot from this recording, should you keep the second program’s commands?

**Keeping the late corrections led to 406 sustained pickups in 512 trials. Ignoring them led to 364.** That’s 42 more pickups on the same 512 starting positions, a gain of 8.2 percentage points. With an earlier takeover, the difference was small and uncertain.

**For builders** — Save who controlled the arm at each step. Check whether your training filter drops the part where the gripper closes. A rule that looks only at the first command can mix controllers or discard a whole grasp. Keep the source recording so you can compare both choices.

The simulated SO-101 knew the cube’s position. Both teachers were software, and the second had more demonstrations to learn from. Students made their attempts alone. We didn’t test a human operator, a camera policy, or a physical arm here.

[Compare the results interactively](https://rumirobotics.com/pickup-handoffs/) · [Sources and prior work](SOURCES.md) · [Repeat the experiment](#reproduction)

## What changed

We fitted separate first controllers on six simulated recordings each and a second controller on all 50. In each of 16 groups, the first controller began 18 new demonstrations. We chose the six scenes where the controllers' planned commands differed most and switched control on those scenes. Every attempted demonstration, including every failure, stayed in the collection. This is a deliberately high intervention rate, chosen to expose the effect. No person operated the simulated arm.

Four versions of the student trained from those recordings in each group. All learned 100 successive joint commands per eligible observation through a small local regression model. Each student received the cube’s true position four times and controlled the arm on its own. Students in the same group faced the same 32 new cube poses. An attempt counted only when both sides of the gripper held the cube more than 5 cm above its starting height at each of the final ten sampled steps. We ran 4,096 student trials across two switch times and four rules. They cover 512 different starts.

| What the student saw | Later switch, step 136 | Earlier switch, step 96 |
|---|---:|---:|
| Every target in a sequence starting with the first controller | 406/512 (79.3%) | 367/512 (71.7%) |
| Same starts, ignore commands from the second controller | 364/512 (71.1%) | 362/512 (70.7%) |
| Keep corrections, remove just as many ordinary targets at matching times | 405/512 (79.1%) | 363/512 (70.9%) |
| Original commands throughout, with the same eligible starts | 368/512 (71.9%) | 361/512 (70.5%) |

**Main result.** At the later switch, keeping takeover targets won on 51 scenes and lost on nine. The other 452 scenes had identical success or failure. The difference was +8.20 percentage points. A 95% interval from resampling complete training groups spanned +3.71 to +13.09 points. Twelve groups improved, two tied, and two declined. Counting even a momentary pickup gave 413 versus 367. The same-clock control scored just one pickup below keeping everything. Replacing the switched commands with the original controller's own commands at unchanged sample count cost 38 successes. The latter contrast is particularly useful because the late handoff happens after the last observation.

**Earlier switch.** The difference was +0.98 points, with a range from −1.76 to +3.52. This comparison was exploratory. A change in timing also changes which complete windows are eligible. When the second controller took over at step 96, the final example started under its control and was never used. Only 30 issued commands per assisted attempt could now directly benefit from the second controller’s targets. At the later switch, 90 could. See [the counting clarification](DESIGN-NOTE.md).

## The missing grasp example (exploratory)

This extra comparison was chosen after the first result and reused the same evaluation scenes. We restored the six previously excluded final examples per training group after an early switch. The prior phases were identical. That raised the sustained pickup count from 367 to 448 out of 512, a gain of 15.82 percentage points. There were 83 wins and two losses. Replacing six ordinary examples instead of adding data gave 439 pickups with the original example count. Restoring the equivalent final examples from the first controller's unassisted runs gave 364. Both the state and command in those original examples can differ. [Exploratory protocol](FOLLOWUP.md).

This gives a concrete reason to inspect who controls the gripper when the arm closes. The original rule silently excluded every final example in which the second controller directed the grasp after the early switch.

## A fresh test of the missing grasp example

We froze the follow-up question, drew 16 new groups from the same underlying archive, switched on the two highest-disagreement attempts per group instead of six, and used 512 new test starts. Steps through 125 were identical across the four students on every start. Only the frequency resembles the five handoffs in 49 successful pen recordings. The two studies use different tasks, inputs, and models. [Fresh test design](REPLICATION.md) · [Paired results](fresh-summary.json)

| Final grasp training examples per group | Sustained pickups | Change against skipping |
|---|---:|---:|
| Skip the two examples starting under the second controller, leaving 16 | 369/512 (72.1%) | Reference |
| Restore both examples for 18 total | 391/512 (76.4%) | +4.30 points |
| Swap them in for two other examples for 16 total | 397/512 (77.5%) | +5.47 points |
| Use two replays without a switch for 18 total | 375/512 (73.2%) | +1.17 points |

**The direction held with a smaller effect.** Restoring the two examples won 29 paired starts and lost seven. The 95% interval for the improvement was +0.98 to +8.01 percentage points. Eleven groups improved, two tied, and three declined. Two groups contributed 13 of the 22 net additional successes. Counting momentary lifts gave 400 versus 376. Swapping beat skipping at a fixed count, but its difference from simply restoring was uncertain. This does not justify pruning ordinary examples. The new groups share the same archive, model family, and task. Changing both scene selection and assistance frequency prevents attributing the smaller effect to frequency alone.

Across all three comparisons, the simulator ran 4,096 main, 1,536 exploratory, and 2,048 fresh unassisted student trials, for 7,680 total. The total number of different test scenes is **1,024** unique initial test poses. The 256 additional displacement trials, collection runs, and reruns are excluded from those totals.

## Helping during recording versus learning to do it alone

The 96 selected starts were each run with and without a switch. They were harder by construction in terms of planned command disagreement. A late switch rescued 22 failures and spoiled three successful pickups. An early switch rescued 36 and spoiled three. More rescues during collection did not automatically translate into more unassisted pickups with robot-start filtering. The selected attempts are a stress sample and cannot estimate a real intervention rate.

In a separate check, we moved the virtual cube sideways by 2 cm at step 60. The late keep student completed 98 of 128 pickups when it looked again and six with its initial estimate frozen. This artificial displacement verifies that re-observation mattered. It does not measure camera reliability.

## Limits and decisions

- This is a simple phase-based model trained on simulated cubes. The [previous ACT pen study](../training_targets/) involved a camera and human interventions on recorded data. Its small command-prediction difference cannot be converted into a pickup rate.
- Nothing here establishes whether human corrections generally help or whether a learned arm can handle an unobserved visual failure. The second controller used the same model family and more archive examples. The selection rule, shared reference archive, and simulator constrain the inference.
- The uncertainty intervals cover differences between the 16 groups conditional on that archive. There are 512 different starting scenes per comparison. The arms of a pair share their initial scene. The tests are correlated. Only later keep versus ignore on sustained pickup was primary. Other contrasts were exploratory.
- A good first diagnostic reports the windows that are lost, who issued the grip and lift commands, and how many targets would actually be used. Save the original data. Leave any removal rule optional.

## Reproduction

Run the commands below from `experiments/pickup_handoffs`. We used Linux and CPython 3.12.16. The locked dependencies were installed in a fresh environment. The first simulation block reproduced byte for byte there. The standard models use the simulator's efficient joint-control path. Sixteen holdout replays also matched the environment's public step method, including command hashes and hit strings. Running the unmodified task never actuates equipment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-linux-py312.lock
python -B -m unittest test_model test_analysis test_followup -v
python -B verify.py --csv counted.csv
python -B recount_extra.py > counted-extra.json
cmp counted-extra.json extra-summary.json
python -B recount_fresh.py > counted-fresh.json
cmp counted-fresh.json fresh-summary.json
```

These checks recount saved outcomes. The following recreates the physics runs. The first run downloads one public 4.4 MiB Parquet file and verifies its digest. Change the worker count to suit available CPU and RAM. Keep assertions on.

```sh
python -B run.py --workers 3 --out rerun
python -B verify.py rerun
python -B followup.py --workers 3 --input rerun --out rerun-extra
python -B recount_extra.py --input rerun --extra rerun-extra > rerun-extra.json
cmp rerun-extra.json extra-summary.json
python -B replicate.py --workers 3 --out rerun-fresh
python -B recount_fresh.py rerun-fresh > rerun-fresh.json
cmp rerun-fresh.json fresh-summary.json
```

For a one-block smoke test, use `python run.py --workers 1 --blocks 0 --out sample` and `cmp sample/block-00.json out/block-00.json`. Floating point operations and contact outcomes can vary between platforms. To inspect new results directly, run `python analyze.py rerun`. The full set of 16 blocks is required for that recount.

[Original design](PLAN.md) · [Implementation correction](DESIGN-NOTE.md) · [Exploratory extension](FOLLOWUP.md) · [Paired main results](pickups.csv) · [Full analysis](summary.json) · [Extension results](extra-summary.json)

The JSON files in `out`, `extra`, and `fresh` contain derived outcomes, command digests, initial simulator poses, and per-step hit indicators. They omit source commands, third-party media, and weights. Collection rows can reuse the same original run when control is unchanged. They should never be counted as independent attempts. The paired CSV uses one line per switch time and test start. A one denotes a sustained pickup.
