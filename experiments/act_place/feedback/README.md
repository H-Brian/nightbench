# Can an SO-101 place a cube without a clock?

**Recent joint movement was enough for 81 of 96 simulated placements.** The same model design with just the current joint positions and task description completed zero. On 96 additional starts the movement model placed 90 cubes. An explicit clock remained the strongest reference in this fixed-duration task.

The [previous experiment](../) found that a policy could carry the cube and then fail to let go. Here we replaced its elapsed-time inputs with a short record of how the arm had moved, a camera measurement of the cube, or both. We trained a separate action chunking transformer (ACT) for each input set and model seed.

## What changed

Every policy received the same current joint angles, initial cube coordinates in polar form, and requested turn. Each extra input below is relative to that common information. Scores count placements out of 96 per column.

| Extra input | Original starts | Placements by seed | Fresh starts |
|---|---:|---:|---:|
| None | 0 | 0, 0, 0 | 0 |
| Cube tracker | 0 | 0, 0, 0 | 0 |
| Recent movement | 81 | 26, 26, 29 | 90 |
| Movement and tracker | 78 | 25, 25, 28 | 88 |
| Elapsed time | 95 | 32, 31, 32 | 94 |

**The combined policy missed the [planned minimum](PLAN.md).** We required 80 placements overall and 24 on each seed. It cleared the per-seed requirement. Its 96 lifts and 95 carries led to 78 placements. We kept that decision even after the better result on fresh starts. The movement-only comparison cleared both numerical thresholds. These are small differences between policies with and without a camera. Adding the tracker gained six placements and lost nine on the first set. It gained three and lost five on fresh starts.

The tracker by itself produced 87 carries and no placements. A grasp was still present during the final window on 92 attempts. Only one of 96 movement-only attempts and one of 96 combined attempts registered a grasp during that window. The cube finished outside the 30 mm target radius on 12 of the 15 movement-only misses and 15 of the 18 combined misses. In six misses for each policy it was inside the radius at the last detected grasp and finished outside. Last grasp is a contact measurement. It does not establish what caused the cube to move.

The separately trained movement model can run without a camera. Freezing the camera **after** training with both inputs had a different effect. When we held the tracker at its first reading, the combined policy lifted 93 cubes, carried zero, and placed zero. Supplying zero movement throughout left it with zero lifts. Both interventions gave the model unfamiliar inputs. They test dependence on signals and do not establish a benefit from adding a camera.

## What if training commands are late?

These comparisons are exploratory. We repeated the planned timing test with both signals. We added the movement-only timing comparison after seeing its clean score. Each cell is a count out of 96 matched starts. Gains and losses compare the same starts before and after repair.

| Policy | Injected offsets | Before | After | Gains / losses |
|---|---|---:|---:|---:|
| Both | 100 ms late | 0 | 81 | 81 / 0 |
| Both | 240 ms late | 0 | 74 | 74 / 0 |
| Both | Mixed | 5 | 85 | 80 / 0 |
| Movement | 100 ms late | 0 | 82 | 82 / 0 |
| Movement | 240 ms late | 0 | 85 | 85 / 0 |
| Movement | Mixed | 9 | 85 | 76 / 0 |

Only recorded command targets used for training shifted. The simulated arm executed every predicted command on schedule. We estimated the shift from changes in joint positions and commands after calibrating on ten separate demonstrations. All injected offsets were recovered for all 80 training demonstrations in each condition. Reversing a shift repeats edge values where samples are missing. The corrected labels still differed from clean targets on 400 rows at 100 ms, 960 at 240 ms, and 544 in the mixed case. Scores above the clean result do not establish an advantage over clean training.

The mixture assigned 16 demonstrations each to −240, −100, 0, +100, and +240 ms with shuffle seed 20261223. In the [clocked comparison](../), a uniform 100 ms delay still allowed 95 placements. The same shift here left both clock-free policies with zero. The effect of a timing mismatch depends on the policy inputs. This simulation gives no estimate of natural recording errors or the benefit of automatically modifying a real dataset.

## How to interpret the evidence

- We kept the [prior task, ACT implementation, data sources, and scorer](../METHODS.md). An attempt lasts eight seconds. A placement requires a grasped lift and a carry near the target. Throughout the last 0.3 seconds the cube must be within 30 mm horizontally and within 5 mm of resting height, with jaws open and no opposing grasp. The scorer sees simulator state. The policy gets no live simulator cube coordinates.
- Movement features are differences from 400 ms ago on all six joints and from 1.2 seconds ago on the base, shoulder, and jaw. We use the oldest available state at startup. History can itself encode task progress. The task has one fixed schedule and we have yet to vary the pace or introduce pauses.
- A fixed 96 × 96 simulated side camera uses simplified robot geometry and one red cube. A threshold on red minus green yields a centroid, area, and visibility flag. The tracker saw the cube in all 32,000 training frames. This tests a color tracker under easy conditions. It says little about learned vision, visual clutter, or a physical arm.
- ACT issues ten commands at a time at 50 Hz, refreshing inputs every 200 ms. Each run kept the original network dimensions and 1,500 updates. The 13 slots previously used for elapsed time now carry nine motion and four camera values, zeroing unused slots. We used the same 80 simulations for training throughout.
- Model seeds 101, 202, and 303 use 32 starts each beginning at scene 7000, 7100, and 7200. The follow-up uses starts beginning at 8000, 8100, and 8200 with the same trained weights. This tests scene variation within the same simulator. Starts share models and demonstrations. We cannot separate seed effects from scene batches.
- The 45 new ACT fits took a median of 45.4 seconds each through the last update on a shared AMD EPYC 9V74 CPU, excluding rendering, evaluation, and checkpoint writes. Parallelism and host load varied. An interrupted camera-only batch was rerun with all three original seeds. We scored 1,632 matched attempts and 480 additional attempts. Separate replays of the two controls, movement-only and combined policies reproduced all 384 clean results and final distances at the saved precision.

**Practical limit.** Keep timing corrections on copies until independent recordings establish whether a real error is present. The result does not establish robustness to changes in pace, pauses, or real camera noise.

## Reproduce

From `experiments/act_place`, run `python feedback/report.py` with the standard library to validate and recount the published [matched trials](results.csv), [additional starts](fresh.csv), and the two original controls in [trials.csv](../trials.csv) and [without_clock.csv](../without_clock.csv).

For full retraining use the [Linux setup](../METHODS.md#run-on-linux) through the clocked and no-clock training steps. Keep the local checkpoints from both. Use Python 3.12 with EGL available through Mesa for CPU rendering. Run the following commands from the same parent directory, one at a time. Reduce the worker count on smaller machines.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONPATH=. MUJOCO_GL=egl
python feedback/images.py
python feedback/check.py
python feedback/sprint.py 4
python feedback/probe.py
python feedback/history_timing.py 4
python feedback/fresh.py 4
python feedback/report.py --collect
python feedback/verify.py
```

The image pass checks joint positions against the saved demonstrations. The input check replaces every clock value with NaN and compares training and replay inputs at all 40 decisions in one scene. The replay audit checks clean outcomes and final distances using fresh simulator instances. Numerical differences across renderers, physics, or Torch builds can change individual trajectories. Use `--collect` only to replace the two tables with local runs.

In the tables, `mode` is the shift in 20 ms frames, `mix` is the balanced mixture, and `fix_` means estimated repair. `mm` is final horizontal distance. `visible` counts positive tracker readings over 40 decisions and is zero when no tracker is used. `final_grip` records any opposing grasp in the last 15 samples. `final_open` requires the jaw to be open in all 15. The `frozen` and `static` rows are the two input interventions on the clean combined weights.
