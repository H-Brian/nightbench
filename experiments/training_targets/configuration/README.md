# Which attempts are in the published training configuration?

The [project's README](https://github.com/TakuyaHiraoka/LeRobot-Playground/blob/e56196c0afea029da212b6b518226eda3ddf8056/README.md#L113-L135) links a public SO-101 ACT fine-tune. Its [saved training options](https://huggingface.co/TakuyaHiraoka/act_so101_pick_diverse_objects_reinforce/blob/c15297abaf2c152e7fd965322b55a6621aaf4858/train_config.json) list 49 recordings. Their IDs and order exactly match the attempts with positive terminal reward in this [public dataset snapshot](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85). Five include human control (34, 38, 39, 41, 43).

The release lists 1,000 steps in batches of 32. The larger numbers in the README are an example. The published options give the dataset name but leave its revision unset. They do not identify the exact LeRobot installation, local data copy, patches, batches, or updates used in that training job. These checks cannot establish what a particular released model learned. Dual human and robot supervision can be intentional. A label of task success can be accurate when a human helps.

## Independent arithmetic check

The model predicts 100 successive commands starting at the observation. Consider each of 17,437 starting rows once. For a command at zero-based row t in an attempt, the number of windows that contain it is min(t + 1, 100). No window crosses an attempt boundary. Repeating the last command to fill missing future steps adds padding slots, excluded below.

| Measurement | Count |
|---|---:|
| Distinct rows with operator flags | 1,098 / 17,437 |
| Valid target positions occupied by flagged commands | 109,800 / 1,501,150 |
| Padded positions | 242,550 |
| Windows with only marked targets among valid commands | 1,098 |
| Windows with both controller types | 495 |
| Marked targets still included by checking just the starting flag | 24,750 |

All five takeovers last through the end, so each has 99 mixed windows. Those 24,750 positions are 1 + 2 + … + 99 for each of the five. Many targets are repetitions across overlapping windows. The percentage of target positions does not indicate their share of the loss, gradients, or changes to behavior. The code here reads the published configuration and processed columns directly. It does not invoke a training loop.

With Python 3.12 and PyArrow 22.0.0 installed, run from this directory. Point the first command at a local dataset directory with the 12 pinned data shards and meta/info.json. Only the small training configuration is fetched. Replace `--fetch` with `--config PATH` for local use. No credentials or weights are required.

```sh
python -B config_check.py PATH_TO_RL_DATA --fetch > checked.json
diff -u config_result.json checked.json
python -B -m unittest test_config_check
```

## How to interpret a control mask

The [collection script](https://github.com/TakuyaHiraoka/LeRobot-Playground/blob/e56196c0afea029da212b6b518226eda3ddf8056/rl_rollout_act.py#L526-L582) chooses which command to send after reading the observation. Human assistance can start on a row whose picture still shows the effect of earlier software commands. The [success filter](https://github.com/TakuyaHiraoka/LeRobot-Playground/blob/e56196c0afea029da212b6b518226eda3ddf8056/train_act_filtered.py#L50-L98) works at episode level.

- LeRobot 0.4.4, the version in the project's instructions, requests a [sequence of actions](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/datasets/factory.py#L56-L67). An ordinary extra flag is not automatically expanded across that sequence. Recover flags at all matching target indices, observing the [episode bounds](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/datasets/lerobot_dataset.py#L972-L999).
- In [0.4.4 ACT](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/act/modeling_act.py#L136-L160), masked prediction errors contribute zero to a mean over all elements. The [training-only encoder](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/act/modeling_act.py#L410-L449) separately consumes action values and a padding mask. Suppressing only the prediction error leaves a second path for the excluded targets. Removing every target in a row can still leave a contribution to the auxiliary KL loss. If the intent is complete exclusion, also check which examples remain in that loss, what data determined scaling statistics, and whether earlier help changed the starting situation.
- [Issue 3353](https://github.com/huggingface/lerobot/issues/3353) discusses the loss denominator. [0.7.1](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/act/modeling_act.py#L140-L167) divides the total absolute error by the valid element count. [The Dec 22 main snapshot](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/policies/act/modeling_act.py#L140-L167) uses the newer key `pad.time.action` in place of `action_is_pad`. Neither reviewed version automatically converts the intervention field to a command mask. The current [sample-weighting interface](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/scripts/lerobot_train.py#L235-L250) expects one weight per example.
- The [human-in-the-loop guide](https://github.com/huggingface/lerobot/blob/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/docs/source/hil_data_collection.mdx#L189-L208) describes removing intervention markers on a derived copy before merging recordings with demonstrations. If continuous recording included both sources, check the flags before that step and retain the originals. The default corrections-only workflow records different material.

## Closest research

[Learning from Fleet Experience, Appendix C.2.1](https://arxiv.org/pdf/2610.25736#page=38) checks every valid action in a chunk for the opposite selection goal, keeping human commands and skipping early takeover transients. [Old Experience, New Lessons, Section IV-D](https://arxiv.org/pdf/2611.24273) combines partial human guidance with other accepted supervision using per-step masking in diffusion. [Robots that Collaborate, Appendix A.3](https://arxiv.org/pdf/2606.16490#page=13) uses ACT action-loss masks to supervise particular corrected dimensions. These approaches predate the check. A useful contribution would be a way for builders to see which commands their own data loader and model actually use.
