# Training check • Methods and reproduction

## Try the read-only command audit

A policy is the software choosing the robot's actions. ACT trains on a sequence of commands beginning at a chosen observation. When the recording ends early the loader repeats the last command and marks these repetitions as padding. A takeover can fall within the sequence, even when the software supplied the first command.

Use Python 3.12 and PyArrow 22.0.0 for the small standalone reader. You do not need the checkpoint, PyTorch, or video. Run from this folder.

```sh
python -m pip install pyarrow==22.0.0
python check_commands.py /path/to/lerobot-folder --horizon 100
```

- Choose the number of action targets per example from your training configuration. The execution horizon can differ. The script assumes the current command followed by consecutive future commands, one example per row, without crossing recordings. It includes partial sequences up to their last valid command. A strided sampler, skipped end rows, or other offset convention requires different counting.
- Set `--column intervention` if needed. The default is `is_intervention`. Verify in the collector that 1 means human command and 0 means software command for this row. A contact flag or reset indicator means something else. The reader refuses missing or ambiguous flags. It expects complete ordered data files, zero-based consecutive episodes, and frame numbers. It does not verify timestamps or the action's physical execution.
- Optionally use `--selection my_ids.json` with a JSON array of episode numbers. Omit this argument to scan the whole dataset. The bundled selection_result.json is specific to the source below.
- `crossovers` lists the affected starting indices for each attempt. Intervals include the first number and exclude the second. For example [134,233) in episode 34 means commands 134 to 232 each start a 100-command example with some human targets. Command 233 begins the human portion.
- `policy_start_human_slots` counts repeated target appearances. `distinct_human_from_policy_starts` counts each contributing human command row once. `distinct_commands_in_unmarked_windows` asks what unmarked material remains if all windows containing a human action are thrown away. An unmarked window can start in a state a human helped create.

The checker never changes a training run. Keep original history when converting or merging files. If commands came from both sources, corrections may be desirable. Confirm the goal before separating them.

## What ran

**Authenticity and coverage.** An [independent check](configuration/README.md) retrieved the published fine-tuning options and verified the IDs against the positive terminal rewards. The 49 IDs in selection_result.json equal the positive-reward IDs checked afresh in rollouts.py. The source project names LeRobot 0.4.4. The released training configuration does not specify the dataset revision or the exact runtime. These runs use the public base model and fresh, controlled updates. They do not reconstruct historical optimizer batches. The [public base](https://huggingface.co/TakuyaHiraoka/act_so101_pick_diverse_objects/tree/4cbf28905b71f874a9e10123b01099c0e758bfcf) already learned from related demonstrations and corrections. There is no guarantee of separation from all prior training material. The base snapshot may differ from the author's original initialization.

**Recorded commands.** All 46,016 frames in the 12 wrist videos passed a separate decoding and timing check (inputs/media_result.json). The training loader used a local PyAV backend. The exhaustive 17,437-start pass substituted an empty video result to avoid repeating expensive seeks. LeRobotDataset, its filtered global-to-local index mapping, action lookups, padding, and PyTorch DataLoader remained active. Every returned command in every position matched the reference lookup in the original shards, including clamped padding. The [independent count](oracle/ORACLE.md) is arithmetic over complete history, including a second correction dataset. Only the first dataset was used for training. A tally over starts is different from sampled exposure over a training job.

**Images and preprocessing.** All new model runs decoded real wrist images through the unmodified loader. For the ordinary input, the intervention field had one value per example. The v0.4.4 processor omitted this extra field while preserving the action padding flag. For the repeated fits and stress test we explicitly requested matching future intervention values, compared each with the raw data, and kept the mask outside the processor. The loader and the two scripts for the observed configuration and action-slot arithmetic are separate checks. Some modules share PyTorch and PyArrow.

**Which path do the labels take?** The loss is the number that training tries to reduce. A gradient indicates how changing weights would affect it. ACT's training-only variational encoder can also read target commands to represent the style of an action sequence. The probe uses five 100-command examples, each starting 50 rows before handoff. In the counterfactual version we replaced each human command by the last model command before the switch. All 250 changed. We held the observed image and state fixed, reset model weights and random draws, and kept normalization fixed. Each version ran a real forward and backward pass and a single full AdamW update. Then we compared predictions from the same five separate attempts at row 60.

1. Ordinary training includes all valid commands.
2. The error-only variant removes flagged contributions from the absolute prediction error but preserves the auxiliary KL term and encoder input. It is a constructed partial fix.
3. The joint variant passes the union of actual padding and excluded positions to the underlying ACT training function, which uses it for both attention and the loss. Fully excluded rows must be skipped to avoid auxiliary training on them. The probe does not implement a general training patch. The older loss averages over all elements, including zeros. Current releases have different names and reductions.

The first probe used the base checkpoint's statistics and seed 1000. A sensitivity check used the raw dataset statistics, including its wrist statistics, and seed 1001. That second setup varies two factors and is not the follow-on release's exact image normalization. Replacing only padded values is the negative control. The mean prediction difference averages absolute changes across all six standardized outputs and 100 command steps on five held-out images. A result of zero applies only to the fixed examples, operations, and statistics tested. It says nothing about observations after a takeover.

**Feature scaling.** Normalization subtracts a per-feature mean and divides by its spread. We downloaded the follow-on model's saved normalizer and compared its tensors directly against the dataset numbers after conversion to float32. Its action and state means and spreads match the full dataset. Its camera statistics match the base instead. The saved action count is 46,016. These numbers can include material that a later reward filter excludes. This is common preprocessing and is not evidence that a failure was used as an example to copy. Refitting means and spreads on selected successes with and without flagged rows is a separate numerical sensitivity exercise in results/scales.json.

**Repeated training.** The base ACT has 51,597,190 parameters. For each of 603 examples sampled at offsets 0, 30, 60, and so on within the 49 successes, we used the real image (480 × 640), joints, pretrained observation encoder, and transformer. The frozen input to the final layer was cached in evaluation mode without ground-truth commands or a sampled training latent. We checked that using the actual final layer gave identical predictions. Each fit retrained only that layer (3,078 weights and biases). The loss used the v0.4.4 fixed-size L1 average, with invalid positions set to zero. No training-only encoder was used in these repeated fits. All methods started from the same head and an empty optimizer. Training files 3 and 5 contain all five takeovers. Test files 0, 6, 7, 9, and 10 contain no takeovers. Each run uses ten epochs with AdamW at 0.00001, batch size 32, and a shuffle seed from 101 through 105. Within each seed the three matched conditions use identical example order, optimizer, and step count. We chose 1% relative change as a practical reference before the primary comparison, without a formal equivalence test. All-start and discard runs can differ in number of inputs or steps.

The placebo removes equally long final segments on other complete, entirely unmarked sequences, matched by video and nearest available within-attempt offset. It keeps all the real human positions. It controls for the quantity of supervision removed. It is not a perfect match on behavior or task phase. Five seeds control shuffling, not the choice of recordings. All 49 successes were the pen task. The eight toy attempts had no successes.

**Evaluation.** Mean absolute error (MAE) is computed over six standardized command components and valid positions, then averaged equally across held-out episodes. Lower is closer to the recorded command. A change of minus one percent means a 1% reduction in this error. It is unrelated to a percentage point of task success. Consecutive targets overlap. We do not treat positions as independent trials. Video files separate training and test examples within a fit. They need not identify distinct sessions, operators, or environments. The small secondary test holds out one of the two files with human inputs at a time. It averages over marked or unmarked positions separately, treating each contributing episode equally. That secondary analysis is exploratory. The held-out human portions came from one and four attempts respectively. Results are in [secondary.json](results/secondary.json).

The three-step stress test retrains the full model on 15 intentionally mixed examples. We used five images per step, first 75 commands before each takeover, then 50, then 25. The second run reverses these steps. It uses the follow-on normalization, so the held-out data contributes to the fixed scaling only. It evaluates one start in each of the 29 other successes. It cannot establish a typical treatment effect, even if the sign is consistent. Outputs in recorded units are action-scale numbers, not measured degrees of robot movement.

## Reproduce from public sources

Linux x86-64, Python 3.12.16, CPU, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, LeRobot 0.4.4, PyAV 15.1.0. The package list is a minimal runtime for the invoked paths. It excludes unused LeRobot hardware and interface extras. The installed OpenCV build in this run is newer than the pinned LeRobot package's declared range. The video path used here is PyAV. Do not put this environment on a robot.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps -r requirements.txt
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu
python -m pip install --no-deps lerobot==0.4.4
python -B verify.py
python -B -m unittest test_commands test_model
(cd configuration && python -B -m unittest test_config_check)
(cd oracle && python -B -m unittest test_oracle)
bash replay.sh "$(mktemp -d)"
```

Running verify.py alone checks the saved outputs with the Python standard library. The shell script downloads public pinned inputs, checks their hashes, runs the loader and model comparisons, and writes separate results under the specified cache. Use a new, writable cache. The scripts do not require login. They never upload anything. The upstream package can print a torchvision deprecation warning. CPU libraries, stochastic training, and floating point can affect exact rerun measurements. Keep assertions enabled. No images, video, raw commands, cached representations, or model weights are included.

The [reverse-order control](results/reverse.json) was added after seeing the first full-model result. A third variant drops the same number of early commands and keeps the end of the sequence, including human commands. It controls for the amount removed. The positions and source of commands are linked here. Reversing example order and changing the random seed together probes stability without identifying which one affects the answer.
