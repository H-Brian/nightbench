# Two cameras, three inputs. Should the last picture be black?

**Check what the publisher actually passed to the model.** One released SO-101 cube model lists three cameras. Its evaluation code supplies an overhead image and a wrist image. When we added a black picture as a third live view, the first shoulder target changed by a median **25.4°**. We saw a change in all 12 simulated starts. Removing the unused name from the loaded configuration, while continuing to send the two views, left all 50 predicted targets identical after clipping in every start.

This is a change in requested position. No hardware was connected. We ran the published weights locally and generated views in MuJoCo. We have no evidence for a general rule about missing video.

[Compare the starts interactively](https://rumirobotics.com/camera-views/#third-camera) · [Protocol and additions](protocol.md) · [Reproduction steps](#repeat-the-test)

## What changed in the commands?

Both images were correct throughout. We held the joint readings, words “pick up the cube” and random draw fixed within each start. We compared each intervention against supplying just the two images. The table shows median absolute changes in degrees after applying the simulator’s joint limits. For each start we took the largest difference across the five arm joints, then the median across starts. The gripper hinge is separate.

| Third input | First arm target | Peak over 50 steps | First gripper target |
| --- | ---: | ---: | ---: |
| Black image | 25.4° | 25.5° | 1.5° |
| Mid-gray image | 20.3° | 21.1° | 1.7° |
| Masked black | 0.006° | 0.058° | 0.001° |
| Name removed | 0° | 0° | 0° |
| Unchanged repeat | 0° | 0° | 0° |

The first shoulder difference with a visible black image ranged from 23.0° to 27.4°. These are 12 initial states of one model, one task and one simulator. The 50 predictions per state belong to one plan. Our screen distinguishes numerical changes above 0.00001 radians. That threshold has no safety or physical interpretation.

### Is the mask working?

The third image is marked present unless explicitly masked. LeRobot maps raw black to −1 and mid-gray (0.5) to zero. With a false availability flag the third image still adds positions to the input sequence. See [LeRobot’s image preparation](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/smolvla/modeling_smolvla.py#L334-L380).

After seeing a small difference between masking and omission, we reran the first three starts. Turning the masked image from black to white left all raw outputs identical. The largest masked-versus-omitted target gap was **0.0635°** with the loaded model’s default mix of bfloat16 and float32 parameters. Running the loaded model entirely in float32 reduced that maximum to **0.000038°**. This is consistent with numerical sensitivity. We have not isolated a specific operation or established behavior for other images or runtimes.

## Did the arm lift the cube?

In the first 4 of 20 planned pairs, the simulated arm held the cube at least 30 mm up for ten consecutive checks in 2 of 4 attempts with two images and 0 of 4 with black added. This small pilot leaves the effect on pickup success unresolved.

| Start seed | Two views | With black |
| --- | ---: | ---: |
| 201 | 2400 ms | No grasp |
| 202 | Below 30 mm | No grasp |
| 203 | 2240 ms | No grasp |
| 204 | No grasp | No grasp |

Longest continuous hold at least 30 mm above rest. Ten consecutive checks at 50 Hz count as a 200 ms hold. A short hold at the time limit can be cut off.

- **Measure.** Require a detected grasp while the cube is at least 30 mm above rest for ten consecutive 50 Hz checks. Each pair starts from identical simulator state and pixels. Both receive identical sampling noise per plan. Subsequent images reflect each model-driven trajectory.
- **Control.** A scripted controller with access to the cube pose held it on all 20 planned starts. This checks reachability. It has information the model never gets.
- **Scope.** We ran 600 control steps per attempt, replanning every 50. The publisher used a different LeRobot stack and an 800-step default. We score sustained pickup only. This pilot cannot rank remedies or establish real-world pickup rates.

### Which camera names are actually used?

A separate configuration check compared the names in two pinned data collections with their model inputs, applying any saved renaming first. The cube model had one unmatched name, `observation.images.camera3`. The [eraser model](https://huggingface.co/makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54/tree/53dfc9404e2133f1b9673fa4d011ddf4b3d82ad8) had none. Its wrist and front names already match. An empty rename map alone is no reason to flag a model. This comparison used metadata only. [Inspect the comparison](mappings.py) and [its control sources](control_sources.json). It cannot reconstruct training batches or infer the right response to a camera failure.

## What others already established

[LeRobot issue 4517](https://github.com/huggingface/lerobot/issues/4517#issuecomment-5448514682) describes camera declarations with no mapped input. [LeRobot Dataset Lint](https://github.com/easyrider11/lerobot-dataset-lint#checkpoint-mode) already flags this pattern as K003. [Viam’s service](https://github.com/viam-labs/vla-inference-service#unused_image_features) supports excluding unused features. Its [model review](https://huggingface.co/viamrobotics/smolvla-box-bot/discussions/1) tested removing the declaration and supplying filler images on another checkpoint. [One SO-101 builder](https://ratelcode.github.io/blog/smolvla_tuning_03_camera_slot/) reported that supplying zeros restored a stalled pickup. The configurations and scoring differ. The [LIBERO ablations](https://github.com/chaoshengsc/libero-camera-ablation) tested changes to active views. Here both active views stay intact. [Missing an earlier view](https://github.com/huggingface/lerobot/issues/5118) can shift the remaining inputs, a different problem.

We followed the two-view route in the [publisher’s evaluator](https://github.com/zwaneiz/so101-vla-pickplace/blob/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca/pickplace_v2/scripts/eval_pick.py#L249-L255). The saved mapping agrees, but we did not observe the original training batches. This study adds controlled command comparisons, a mask diagnostic and a simulated pilot. We did not retrain a model or send commands to equipment.

## Repeat the test

For a standard-library check of the saved measurements from this directory, run the two commands below with Python 3.12 and assertions enabled. The tests reject altered controls, masks and unmatched starting states.

```sh
python -m unittest -v test_slots
python recount.py
```

For new inference, use a separate Python 3.12 environment with Linux software EGL and Mesa. Install CPU PyTorch 2.8.0 and torchvision 0.23.0 first. The requirements capture the key versions from the working environment. A clean dependency installation has not been validated. The initial download is about 920 MB plus packages. [Model](https://huggingface.co/zwan1003/pickplace_skills_vla_v3_2_ckpt060k/tree/546909c8831512198fb732748a47e9dec11f5222), [normalization reference](https://huggingface.co/datasets/zwan1003/pickplace_skills_v3_2/tree/5b6ee9a080a9f076b45d6a6e7be956941df29178) and processor files are pinned in [sources.json](sources.json). The [simulator adapter](scene.py) uses the publisher’s [MuJoCo task](https://github.com/zwaneiz/so101-vla-pickplace/tree/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca). Review the three digest-checked modules in src before executing them. The simulator needs a writable installation directory for temporary XML.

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
python paired.py cache/weights cache/base my_run --limit 4
python recount.py my_run
```

The final paired command resumes from complete rows. Use a fresh directory after any change in settings. Extending to 20 pairs is a separate step. Do not merge outputs from different runtimes. Pixel values, numerical residuals and task outcomes can vary with CPU, libraries and rendering. Saved rows are summaries in radians, metres and control steps. No camera frames or weights are included.
