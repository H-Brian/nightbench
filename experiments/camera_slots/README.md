# Two cameras, three inputs. Should the last picture be black?

**Check what the publisher actually passed to the model.** One released SO-101 cube model lists three cameras. Its evaluation code supplies an overhead image and a wrist image. When we added a black picture as a third live view, the first shoulder target changed by a median **25.4°**. We saw a change in all 12 simulated starts. Removing the unused name from the loaded configuration, while continuing to send the two views, left all 50 predicted targets identical after clipping in every start.

On 20 separate simulated starts, the arm picked up the cube **7 times with two views and 0 times with black added**. A second model also changed its commands on recorded examples. None of these tests involved driving a physical arm.

[Compare the starts interactively](https://rumirobotics.com/camera-views/#third-camera) · [Protocol and additions](protocol.md) · [Reproduction steps](#repeat-the-test)

**What about a smaller change?** [Moving only the top view ahead by one frame](LAG.md) changed the arm plans less than a single fresh random draw in all ten recorded windows. Arm error rose in five windows and fell in five.

## What changed in the commands?

Both images were correct throughout. We held the joint readings, words “pick up the cube”, and random draw fixed within each start. We compared each intervention against supplying just the two images. The table shows median absolute changes in degrees after applying the simulator’s joint limits. For each start we took the largest difference across the five arm joints, then the median across starts. The gripper hinge is separate.

| Third input | First arm target | Peak over 50 steps | First gripper target |
| --- | ---: | ---: | ---: |
| Black image | 25.4° | 25.5° | 1.5° |
| Mid-gray image | 20.3° | 21.1° | 1.7° |
| Masked black | 0.006° | 0.058° | 0.001° |
| Name removed | 0° | 0° | 0° |
| Unchanged repeat | 0° | 0° | 0° |

The first shoulder difference with a visible black image ranged from 23.0° to 27.4°. These are 12 initial states of one model, one task, and one simulator. The 50 predictions per state belong to one plan. Our screen distinguishes numerical changes above 0.00001 radians. That threshold has no safety or physical interpretation.

### Is the mask working?

The third image is marked present unless explicitly masked. LeRobot maps raw black to −1 and mid-gray (0.5) to zero. With a false availability flag the third image still adds positions to the input sequence. See [LeRobot’s image preparation](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/smolvla/modeling_smolvla.py#L334-L380).

After seeing a small difference between masking and omission, we reran the first three starts. Turning the masked image from black to white left all raw outputs identical. The largest masked-versus-omitted target gap was **0.0635°** with the loaded model’s default mix of bfloat16 and float32 parameters. Running the loaded model entirely in float32 reduced that maximum to **0.000038°**. This is consistent with numerical sensitivity. We have not isolated a specific operation or established behavior for other images or runtimes.

## Did the arm lift the cube?

Across **20 matched starts**, the model achieved **7 pickups with the two original images and 0 with a black third image**. The two-view setup won seven pairs. Neither setup succeeded in the other 13.

| Starts | Two views | With black |
| --- | ---: | ---: |
| First four, seeds 201–204 | 2/4 | 0/4 |
| Remaining 16, seeds 205–220 | 5/16 | 0/16 |
| All planned starts | 7/20 | 0/20 |

A pickup required the gripper to hold the cube at least 30 mm above rest for ten consecutive checks at 50 Hz. Each attempt ran for 600 steps. We counted a qualifying hold even if the arm dropped the cube later. With two views, the arm grasped the cube in 13 attempts, lifted it long enough in seven, and still held it up at the final check in five. With black added, the simulator detected no grasps. [See all 20 pairs](evidence/paired.jsonl).

- Both runs started from identical simulator state and pixels. We paired the sampling noise at each replan, every 50 steps. Subsequent images reflect the arm’s own actions.
- A scripted controller with the cube position held it at all 20 starts. This checks reachability. It had information the model never received.
- The publisher uses a different LeRobot stack and an 800-step default. These 20 fixed positions, with one random sequence per position, describe this particular comparison. We did not run masked or gray pickup trials. We have no physical success rates.

## Did the change carry over to another model?

**Yes for the commands. Pickup success on this model is unknown.** We ran the [aakashv100 SO-101 pick-and-place model](https://huggingface.co/aakashv100/smolvla_so101_pick_place_random/tree/544904b6dcea2dde3fc1a091237c1fd786f30e78) on two moments in each of the publisher’s five [validation recordings](https://huggingface.co/datasets/aakashv100/so101-pick-place-random-trimmed/tree/2163b8ff6999d41556dcfcad28c3954e9f421bf6). This checkpoint comes from a different publisher and training run. Both models share the SmolVLA family.

We kept the top and gripper images, joint readings, requested task, and random numbers fixed. Adding a visible black picture changed the predicted arm commands in **10 of 10 windows**. In **9 of 10**, the change exceeded that from drawing fresh random numbers once with the original two images. The exception was episode 39 at frame 174 (0.075 for black, 0.082 for the fresh draw). A single redraw gives a point of comparison, not a bound on ordinary variation.

| Input | Change in arm commands | Distance to recorded arm commands | Distance to recorded gripper commands |
| --- | ---: | ---: | ---: |
| Two mapped views | — | 0.0971 | 0.0406 |
| Two + visible black | 0.1721 | 0.2266 | 0.0990 |
| Two + visible mid-gray | 0.1895 | 0.2357 | 0.0914 |
| Two + masked black | 0.0004 | 0.0971 | 0.0405 |
| Fresh random draw, two views | 0.0508 | 0.1022 | 0.0329 |
| Remove unused declaration or repeat | 0 | 0.0971 | 0.0406 |

**Reading the table.** A plan contains 50 commands. We compared predicted positions with recorded targets before any deployment limits. We divided each absolute difference by the saved standard deviation for that joint, then averaged over the 50 commands and five arm joints or the gripper alone. The first column of numbers is the median change from the two-view plan across ten moments. The other columns are mean distances to recorded targets. We have no verified conversion to degrees here. Raw first-command and peak differences in the dataset's own units are in [the saved summaries](evidence/recorded.jsonl).

Arm error with black was higher in all ten windows. Gripper error fell once, at frame 727 in episode 47 (0.1914 to 0.1785). Our scale factors match the statistics across all 58,251 dataset frames. This score differs from the model card’s validation loss. A robot can succeed by moving differently from a demonstration, so this comparison cannot measure task failure. The windows are related within each episode. We used the publisher’s validation list and saved scaling statistics. The training configuration does not pin a dataset revision. We cannot independently verify which frames were held out or reconstruct the original training batches.

[Explore both joints and gripper](https://rumirobotics.com/camera-views/#recorded-check) · [How to repeat the replay](#replaying-the-second-model)

## What should I check on my model?

| What you can verify | Next step |
| --- | --- |
| Both documented views work and only a trailing name is unexplained | Start with the publisher’s actual evaluation inputs. Compare predicted commands on saved examples with fixed random draws before changing the recipe. |
| The third view is real | Keep it. For example, the [bowl model’s card](https://huggingface.co/zero-runtime/smolvla_so101_pick_place_bowl/blob/01696240d9ade44c4cbdf3a6647c520fb3ef3d93/README.md) assigns camera 3 to the side view. We inspected the card only. |
| An active view is lost, the order is unclear, or training used deliberate padding | Stop here. Check the training and evaluation pipeline for that model. This comparison cannot determine a replacement. |

We are keeping this as a repeatable check inside the experiment. Two releases justify comparing command changes. Only one has matched task outcomes, and other builders report different results. We have no basis for an automatic fix.


### Which camera names are actually used?

A separate configuration check compared the names in two pinned data collections with their model inputs, applying any saved renaming first. The cube model had one unmatched name, `observation.images.camera3`. The [eraser model](https://huggingface.co/makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54/tree/53dfc9404e2133f1b9673fa4d011ddf4b3d82ad8) had none. Its wrist and front names already match. An empty rename map alone is no reason to flag a model. This comparison used metadata only. [Inspect the comparison](mappings.py) and [its control sources](control_sources.json). It cannot reconstruct training batches or infer the right response to a camera failure.

## What others already established

[LeRobot issue 4517](https://github.com/huggingface/lerobot/issues/4517#issuecomment-5448514682) describes camera declarations with no mapped input. [LeRobot Dataset Lint](https://github.com/easyrider11/lerobot-dataset-lint#checkpoint-mode) already flags this pattern as K003. [Viam’s service](https://github.com/viam-labs/vla-inference-service#unused_image_features) supports excluding unused features. Its [model review](https://huggingface.co/viamrobotics/smolvla-box-bot/discussions/1) tested removing the declaration and supplying filler images on another checkpoint. [One SO-101 builder](https://ratelcode.github.io/blog/smolvla_tuning_03_camera_slot/) reported that supplying zeros restored a stalled pickup. The configurations and scoring differ. The [LIBERO ablations](https://github.com/chaoshengsc/libero-camera-ablation) tested changes to active views. Here both active views stay intact. [Missing an earlier view](https://github.com/huggingface/lerobot/issues/5118) can shift the remaining inputs, a different problem.

We followed the two-view route in the [publisher’s evaluator](https://github.com/zwaneiz/so101-vla-pickplace/blob/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca/pickplace_v2/scripts/eval_pick.py#L249-L255). The saved mapping agrees, but we did not observe the original training batches. Here we measured how a change in commands played out during 20 matched simulated starts and checked command sensitivity on an independently released model. We did not retrain a model or send commands to equipment.

## Repeat the test

For a standard-library check of the saved measurements from this directory, run the two commands below with Python 3.12 and assertions enabled. The tests reject altered controls, masks, and unmatched starting states.

```sh
python -m unittest discover -v
python recount.py
```

For new inference, use a separate Python 3.12 environment with Linux software EGL and Mesa. Install CPU PyTorch 2.8.0 and torchvision 0.23.0 first. The requirements capture the key versions from the working environment. A clean dependency installation has not been validated. The initial download is about 920 MB plus packages. [Model](https://huggingface.co/zwan1003/pickplace_skills_vla_v3_2_ckpt060k/tree/546909c8831512198fb732748a47e9dec11f5222), [normalization reference](https://huggingface.co/datasets/zwan1003/pickplace_skills_v3_2/tree/5b6ee9a080a9f076b45d6a6e7be956941df29178), and processor files are pinned in [sources.json](sources.json). The [simulator adapter](scene.py) uses the publisher’s [MuJoCo task](https://github.com/zwaneiz/so101-vla-pickplace/tree/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca). Review the three digest-checked modules in src before executing them. The simulator needs a writable installation directory for temporary XML.

```sh
python -m pip install -r requirements.txt
python -m pip check
python fetch.py cache/weights cache/base --download
python mappings.py cache/weights cache/eraser --download
python fetch_scene.py --download
mkdir my_run
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
python run.py cache/weights cache/base my_run/screen.jsonl
python audit.py cache/weights cache/base my_run/audit.jsonl
python control.py > my_run/control.jsonl
python paired.py cache/weights cache/base my_run --limit 20
python recount.py my_run
```

The final paired command resumes from complete rows. Use a fresh directory after any change in settings. Do not merge outputs from different runtimes. Pixel values, numerical residuals, and task outcomes can vary with CPU, libraries, and rendering. Saved rows are summaries in radians, metres, and control steps. No camera frames or weights are included.


### Replaying the second model

Use a separate cache for this model. The extra download is about 1.5 GB. [recorded_sources.json](recorded_sources.json) pins each required file by revision, size, and SHA-256. Review the source cards and terms before downloading. These commands run from this directory after installing the same dependencies and setting the same thread counts as above. No simulator is needed for this part.

```sh
python fetch.py cache/recorded cache/base --recorded --download
mkdir -p my_run
python replay.py cache/recorded cache/base my_run/recorded.jsonl
python -c "from pathlib import Path; from recount import read; from recorded_summary import check_recorded; print(check_recorded(read(Path('my_run/recorded.jsonl'))))"
```

[recorded.py](recorded.py) checks frame indices, labels, timestamps, and 50-command boundaries. It decodes the two 480 × 640 RGB streams using their own video offsets. A square placeholder ensures that gray scales to zero without a black border. [replay.py](replay.py) runs the model and saves distances only. It requires a new output file. [recorded_summary.py](recorded_summary.py) checks the ten records, including control identities and bounds on paired distances. A recount of saved numbers does not run the model.
