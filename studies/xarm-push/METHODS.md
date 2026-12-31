# How to check the xArm results

## Count the hits offline

Run this from the repository root with Python 3.10 or newer. No packages, network access, or robot required.

```sh
python studies/xarm-push/check_results.py
```

The script reads [800 paired cases](results/outcomes.csv) and checks them against the [summary](results/summary.json). Each row has a training seed, a starting layout, and seven pairs of flags. A 1 in a success column means the cube reached the target after at least one command. A 1 in an end_success column means it was in range after the last command. The checker verifies the fit and layout IDs, totals, counts by fit, and changed outcomes compared with one copy. Recounting saved outcomes is separate from retraining.

## Check the source data with Nightbench Mix

From the repository root with the [Hub option](../../MIX.md#compare-public-hugging-face-datasets-directly) installed, compare the pinned [push](https://huggingface.co/datasets/lerobot/xarm_push_medium_replay_image/tree/66545a69ebf4e648ab7ce5ffbe39956e680f6dc8) and [lift](https://huggingface.co/datasets/lerobot/xarm_lift_medium_replay_image/tree/d139df0acc86a5a82375bbc9b07737327f78776d) releases.

```sh
nightbench mix \
  hf://datasets/lerobot/xarm_push_medium_replay_image@66545a69ebf4e648ab7ce5ffbe39956e680f6dc8 \
  hf://datasets/lerobot/xarm_lift_medium_replay_image@d139df0acc86a5a82375bbc9b07737327f78776d \
  --format text
```

The second release adds zero distinct motions. The two data files also have identical SHA-256 digests in the [manifest](manifest.json). Our models use the push data, with full duplication represented by putting the motion pool in the sampler twice. They do not receive task names. This tests a robot learning to push a cube. We cannot infer what a language-conditioned robot would learn from conflicting task instructions.

## Rebuild the experiment

Use a separate environment for the study. The training dependencies are optional and kept out of the Nightbench package. Tested with Python 3.12 on Linux with Mesa EGL. The first run needs internet access, about 330 MB of input downloads plus Python packages, and no GPU. Use a new directory for the generated files if you want to keep a previous run. Leave Python assertions enabled.

```sh
cd studies/xarm-push
python3.12 -m venv .venv
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 JOBS=4
python -m pip install -r requirements.txt
python prepare.py
python train.py
python run_sim.py
python control.py
python order_controls.py
python verify.py
python analyze.py
python check_results.py rerun
```

The last two commands write and check the new results in `rerun/`. Compare that folder with `results/`. Variations in physics, rendering, hardware, or numeric libraries can change individual attempts. Inputs are pinned by revision and SHA-256, including the compressed simulator archive. If a host repacks that archive, verify the new bytes independently. The preparation step extracts scene assets only. It does not run code from that archive.

## Training choices

Each seed from 31 through 38 randomly partitions 800 distinct recordings into 640 for training and 160 reserved for evaluation. The models within each seed share the split and initial weights. Each fit uses exactly 2,000 Adam updates of 128 frames drawn uniformly with replacement. Only the training pool changes. Every episode is 25 commands long.

- **One copy** uses each of the 640 episodes once in the pool.
- **Two copies** concatenates two identical pools. Each original movement keeps the same expected sampling probability. The actual minibatches differ. Fixing the number of passes through the data instead would double the training budget.
- **Uneven copies** reproduces how often episodes occur if every shard of the [older push export](https://huggingface.co/datasets/lerobot/xarm_push_medium_replay_image/tree/3a5e05ff2f34d592afbbc25065045fd08e9aca33) is read. IDs 213–799 appear twice. Only repeats inside the training pool are counted. The repeated portion scored higher on average, so this changes how much weight the better attempts get.
- **Top quarter** keeps the 160 largest sums of recorded rewards. Each score favors proximity to the target and penalizes large commands. An easy starting position can help an attempt rank highly.
- **Random quarter** selects 160 distinct training episodes uniformly. This check was added after the first simulation results.
- **Last 160** uses the highest 160 episode IDs available in training. This is a proxy for later practice. We have no independent wall-clock timestamps.
- **Block-matched random** counts how many of the top quarter fall in each consecutive block of 100 IDs, then draws that many distinct training examples at random from the same block. A matched sample can include top-ranked examples. This holds the broad distribution of IDs constant.

We added both order controls after inspecting the original results. They reuse the same 100 layouts. Treat these comparisons as exploratory. The two new controls make 1,600 additional trials beyond the initial five conditions. The order-matched sample shared 85 to 89 attempts with the highest-scoring 160 in each fit. The last 160 shared 105 to 109.

We used the same network design for all fits. We fit 56 policies for simulation and eight more for the separate exam comparison.

## What the network sees

The [original study](https://www.yunhaifeng.com/FOWM/paper.pdf#page=18) describes this replay collection as attempts made while an agent was learning. A small neural network with three 96-unit hidden layers predicts three movement commands from 15 inputs. A color tracker detects the cube and target in the 84 × 84 camera image. It estimates table positions using the fixed camera calibration, retains the first visible goal, and remembers the last visible cube during occlusion. Default positions apply before detection. Other inputs include the gripper state and command index. The policy receives no exact cube or goal coordinates from the simulator. These are used for scoring and diagnostics.

This is a MuJoCo 3.3.7 adaptation of [SimXarm in FOWM](https://github.com/yunhaif/fowm/tree/bf7985876eb4baa827f41567cb6fb47b5da93ed4/benchmarks/simxarm/simxarm). The model observes the result of each move before choosing the next one. Reset uses independent NumPy seeds, a closed gripper actuator, and 200 settling steps. Each clipped command repeats twice with 40 physics steps per repeat. Following the [evaluation loop](https://github.com/yunhaif/fowm/blob/bf7985876eb4baa827f41567cb6fb47b5da93ed4/src/train_off2on.py#L32-L55), any command endpoint within 5 cm counts, using the 3D center-to-target distance. No layout starts in range.

For CPU speed the camera uses simplified robot surfaces. Contact physics keeps the original meshes. The optional `python sensitivity.py` check uses original surfaces for the first four conditions on 12 layouts for seed 37. We saw 46 of 48 hit/miss outcomes agree. This is a small sensitivity check. Credits and notices are in [LICENSE-SIMXARM](LICENSE-SIMXARM) and [LICENSE-FOWM](LICENSE-FOWM).

## Separate test of familiar recordings

We also measured how much the score changes if a test includes examples used in training. For each seed two networks share 508 training episodes. Each gets its own 132 extra episodes, leaving 28 unseen by either. Each frozen network predicts the commands on two exams. One combines the other network's 132 episodes with the shared 28. The other combines its own 132 with the same 28. Across both models the two exams contain the same recordings in aggregate. This balances difficulty.

The mean absolute error across three command coordinates fell from 0.3116 to 0.3029, a relative reduction of 2.8% when 132 of 160 episodes were familiar. This happened in all eight pairs. Changing the exam cannot change a frozen model's behavior. These are new tests of command prediction, separate from the 5,600 simulated attempts.

## Uncertainty

Differences are paired by training seed and layout. The approximate 95% intervals resample both axes independently with replacement for 30,000 bootstrap draws. Eight training seeds and 100 layouts provide fewer independent comparisons than 800 unrelated trials. Intervals are exploratory and unadjusted for multiple comparisons. They do not establish equivalence, real-world performance, or generalization to another task or model.
