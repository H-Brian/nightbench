# What happens when an AI gets the right pictures in the wrong order?

A wrist camera looks down the gripper. A second camera sees the table. If a robot expects each view in a particular input slot, reversing them can change its commands even when the instruction stays the same.

**For builders** — Save a short demonstration with known camera names and commands. Compare predictions under both assignments before trusting a new setup. Treat a tie as inconclusive. Even a clear winner on recorded commands needs a separate task test.

## Recorded eraser task

We ran two released models on CPU. SmolVLA uses images, task text, and joint readings to predict a sequence of commands. This ACT model uses images and joint readings. We kept each model’s inputs fixed except for the order of the front and wrist views.

| Model | Recorded order identified from first command | From 50 commands | Median error multiplier on reversal, 50 commands |
| --- | ---: | ---: | ---: |
| SmolVLA | 20/20 | 20/20 | 8.25× |
| ACT | 0 decisions, 20 ties | 0 decisions, 20 ties | 1.00× |

The test used the frame 35% into each of 20 recordings from the training source. We set aside the five pilot episodes numbered 0, 6, 12, 18, and 24. We deliberately reversed ten of the remaining inputs using Python random seed 8129. Always trusting the supplied order gets 10/20. Both models saw both candidate orders. Earlier cached predictions that canceled a reversal were discarded. The reported SmolVLA run encoded the actual images for each order directly.

Error is the mean absolute difference from recorded commands starting at that frame, with each of six channels scaled by its saved standard deviation. A route wins only when its worst error beats the other’s best by more than 0.00001. ACT had one prediction per route. SmolVLA used two paired noise draws per episode, seeded at 193 and 194 plus 1,000 times the episode number. We averaged errors across draws, divided reversed by recorded error per episode, then took the median. The multiplier measures disagreement with a demonstration. It cannot tell us the pickup rate or whether the model understood the words.

## A separate cube simulation

We ran a different SO-101 SmolVLA with the fixed instruction “pick up the cube” on five paired MuJoCo starts. Each pair shared initial conditions and random draws. The model saw updated views and joint positions every 50 commands. Each attempt ran for 600 steps at 50 Hz.

| Measure | Overhead then wrist | Reversed |
| --- | ---: | ---: |
| First 50 commands closer to the scripted reference | 5/5 | 0/5 |
| Grasp detected at least once | 5/5 | 1/5 |
| Grasp and 30 mm rise, possibly at different times | 1/5 | 1/5 |
| Both together for ten control samples | 1/5 | 0/5 |

The two lifts happened on different starts. The reversed lift began at step 595, with only six samples available to observe a hold. A scripted control could lift and hold on all five starts. We used LeRobot 0.6.1, MuJoCo 3.9.0, and SO-101 Nexus 0.3.12. The model publisher used a different software stack and an 800-step evaluation. These small paired trials address camera order. They cannot establish real-world success, prompt sensitivity, or model rankings. No hardware was operated.

**Related check.** [What goes in an unused third input?](../camera_slots/) Both real images stay in the right order in this follow-up.

## Check the numbers

From this directory, run `python recount.py` and `python -m unittest -v test_routing` with Python 3.12. Both work offline. They check saved measurements only. Repeating model inference or physics requires the original assets and a separate runner.

- [eraser.csv](eraser.csv) contains per-draw command errors for keeping or reversing the supplied order. A flipped input needs reversal. Horizons 5, 10, and 25 are exploratory. Change is the mean absolute difference between normalized predictions. Gripper differences use the stored gripper scale.
- [cube.json](cube.json) records paired outcomes, heights in metres, and errors against a scripted reference. “Neither” for a reference comparison means a tie.

### Pinned inputs

- [Eraser recordings](https://huggingface.co/datasets/makermods/eraser_place_unblurry_real/tree/325b5699c85050a970aac4756da7689b098299a2) · [SmolVLA](https://huggingface.co/makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54/tree/53dfc9404e2133f1b9673fa4d011ddf4b3d82ad8) · [ACT](https://huggingface.co/makermods/act_makermods_eraser_place_unblurry_real_2026-08-06_19-59-32/tree/719cc4672d6b7f36d6e954137502b5b487a59ece)
- [Cube model](https://huggingface.co/zwan1003/pickplace_skills_vla_v3_2_ckpt060k/tree/546909c8831512198fb732748a47e9dec11f5222) · [Normalization reference](https://huggingface.co/datasets/zwan1003/pickplace_skills_v3_2/tree/5b6ee9a080a9f076b45d6a6e7be956941df29178) · [Simulator and scorer](https://github.com/zwaneiz/so101-vla-pickplace/tree/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca)
- [SmolVLM2 processor](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)

[Interactive camera study](https://rumirobotics.com/camera-views/) · [Try the simpler image check](../camera_sampling/)
