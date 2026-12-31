# Repeat the ACT start selection study

The [plan](PLAN.md) precedes the scores. The one-pass full control was added during training. Tools are read-only with respect to source recordings. Scripts replace local intermediate arrays and outputs in this experiment folder. Work on a copy for a fresh run.

## Check published numbers

Run these commands in this directory. Only report.py needs NumPy. The first check maps each retained start to its original consecutive command indices, clipping no chunks and checking boundaries with unit tests.

```sh
python -m unittest test_mask
python count_windows.py
python report.py
```

The report lists condition, training starts, optimizer steps, median training seconds, and peak MiB, then held-out normalized chunk MAE, gripper MAE in original units, first action normalized MAE, relative percent change against full, 95% paired interval for absolute error difference, and the three seed scores. JSON rows are episode ID, chunk error, jaw error, and first command error. First 12 rows are validation and last 28 are test. Intervals resample the same 28 test episodes across conditions after averaging seeds. They omit uncertainty from training sessions and model initialization.

## Fresh CPU run

Python 3.12.16, NumPy 2.3.5, torch 2.8.0+cpu, PyAV 15.1.0, and PyArrow 27.0.0 on Linux. Use a fresh environment with curl and git. The Git checkout is needed only for one pinned model file. No GPU, checkpoint download, or LeRobot installation is necessary.

```sh
python -m pip install numpy==2.3.5 av==15.1.0 pyarrow==27.0.0
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
git clone --no-checkout https://github.com/huggingface/lerobot.git upstream
git -C upstream checkout e536ac5e4b6f692a05f69b40078ea16ce2faa8fd -- src/lerobot/policies/act/modeling_act.py
export LEROBOT="$PWD/upstream"
python prepare.py
bash run.sh
bash early.sh
python report.py
```

The [SO-101 pen recordings](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85) use the [same file hashes](../review_timing/pens-source.json) as the [previous study](../compress_pick/). Exclude toy and intervention episodes. Verify decoded frame counts, 30 Hz timestamps, episode offsets, and indices. Split by episode in source order (48 train, 12 reserved, 28 test). Include autonomous failures. No filtering on outcome. The split is within one collection and has been used in earlier work. Recorded actions are imitation targets, not independently verified correct commands.

The [LeRobot ACT implementation](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/policies/act/modeling_act.py#L261) is loaded after SHA-256 verification. core.py imports the ACT class and supporting layers without the policy wrapper. The small model uses a 32-wide encoder and decoder with one layer each, four heads, and a 64-wide feedforward block. No VAE or pretrained image backbone. An 8 by 8 RGB thumbnail, averaged from 32 by 32, feeds the environment feature projection and the six joint readings feed the state projection. Ten outputs predict the recorded commands at indices t to t+9 relative to state at t. All inputs and targets share per-column full-training normalization. The state control sets normalized image features to zero. Batch size 128, AdamW at 0.002, L1 loss, one CPU thread. No learning-rate schedule or test-based checkpoint choice.

The timer surrounds training iterations including permutation and batches. It excludes imports, model setup, loading, validation, and preprocessing. The common decode pass with cached downloads took about 28 seconds here. Peak resident memory is Linux process high-water RSS measured through training, before evaluation, in a fresh process per fit. Equal is the same quarter run continued to step 640. Wall times depend on system load. The reported array footprint counts float32 training examples only, excluding source video, model, process, and intermediate caches. Real end-to-end savings with streaming video are unknown.

## Prior work and scope

[FrameSkip](https://aclanthology.org/2026.findings-emnlp.207/) already remaps training frames using motion, visual change, progress, and gripper events. We did not reproduce it. [Temporal Action Selection](https://arxiv.org/abs/2511.04421) concerns using chunk predictions during execution. Our test changes only which starts enter training. [LeRobot's training loop](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/scripts/lerobot_train.py#L845) uses a step budget. Compare the equal-step control before assuming a smaller sampler will train faster.

The second table compares against a separate single pass through all examples with the same 160 updates as four quarter passes. Training restarts with the same seeds. The validation column uses the reserved 12 episodes as a check, without model selection. Negative differences mean lower error. The intervals are descriptive. They do not establish equivalence.
