# When is a robot task finished?

A robot tries to put a marker into a holder. The camera keeps recording after the reviewer’s stopping point. If the gripper opens later, should the software credit the robot with releasing the marker?

**Keep the task stop and the recording end separate.** We replayed the same gripper check at both points in 100 real recordings from the [Mulligan team](https://mulligan.page/). Six marker attempts changed from “no reopening detected” to “reopening detected.” No nut attempts changed. A flag is one piece of evidence about a gripper. It cannot establish that the object landed correctly or who controlled the arm.

[Try the interactive example](https://rumirobotics.com/data-verification/#review-endpoints) · [Proposed upstream fix](https://github.com/ankile/mulligan/pull/1) · [Recount the evidence](#reproduction-and-credit)

| Task | Attempts with extra valid frames | Reopening by task stop | Reopening by last valid frame | Changed flags |
|---|---:|---:|---:|---:|
| Marker into holder | 31/50 | 9/50 | 15/50 | 6/50 |
| Square nut onto peg | 36/50 | 28/50 | 28/50 | 0/50 |

In marker attempt 36, the source reviewer marked frame 64, so the task covered 65 frames counting from zero. The exported recording had 171 valid frames. The extra 106 changed the flag. The other affected attempts were 8, 35, 44, 46, and 48. These are zero-based export IDs.

## What builders can check

When exporting an evaluation, keep the original attempt ID and the reviewed number of steps under robot control. Compare that length with the recording's valid rows, which can include time after the attempt. Show later pictures separately and label them. If the reviewed length is missing, look it up in the original evaluation before scoring. A fixed delay could include a person's reset.

Here is a synthetic check for one recording. The first two rows belong to the task, the third is still valid, and the fourth is padding. The script reports one extra valid row and requests review. It never edits the input.

```sh
cd experiments/review_endpoints
echo '{"done":[0,1,1,1],"valid":[1,1,1,0],"policy_steps":2}' | python endpoint_audit.py
python recount.py
python -m unittest -v
```

Use one episode at a time. The example assumes valid rows come first, with no gaps, and the task completion flag stays on once set within those rows. A review request means the stops differ. It does not imply damaged data.

## How we compared the software

Mulligan already [explains the risk of operator resets](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/real/stage_labeling/events.py). Its [event preparation command](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/real/stage_labeling/prepare_events.py#L59-L63) uses all valid rows if it cannot find `results.json`, as it would for a human demonstration. These two evaluation exports have a split manifest but lack that results file.

We used the manifest to match each exported attempt to its original evaluation. We applied [Mulligan's outcome edits](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/real/eval/outcome_results.py#L203-L210) to the source results, then reran its gripper function on the exported sensor readings through each stop. The original reviewed lengths agreed with the first completed row inclusive, or the end of the valid rows for timeouts, on these files. Do not assume that equivalence for other datasets.

We checked the original and exported records side by side. The frame numbers, gripper readings, completion flags, and validity flags matched across all 24,181 rows. We also ran the event preparation command with its Hub reads directed to local copies of the pinned data. The [proposed guard](https://github.com/ankile/mulligan/pull/1) stopped both exports before writing an events file and processed the two original datasets. The verifier below reproduces the comparison using the upstream functions. The pull request includes the command regression test.

We measured a difference in the event flag for these inputs. We did not reproduce the whole stage labeler or establish that the authors used these exports for scoring. There is no evidence here that their paper's results changed.

## What the AI reviewer saw

We separately asked AI to judge six side-camera pictures per attempt. We scored the 37 successes and 33 failures against the published operator labels, keeping 30 timeouts out of this comparison. Each verdict used a majority of three fresh sessions of the same AI system. The sessions saw the task and batches of pictures without the labels. A tentative answer still counted.

| Instructions | Sixth picture | Matches out of 70 | Failures accepted | Successes missed |
|---|---|---:|---:|---:|
| Short task | Task stop | 64 | 6 | 0 |
| Three AI-generated questions | Task stop | 64 | 5 | 1 |
| Written success definition | Task stop | 54 | 0 | 16 |
| Same definition, exploratory follow-up | Last valid row | 70 | 0 | 0 |

**The checklist broke even.** Requiring all three answers to be yes corrected one verdict and introduced another error. The written definition required the robot to let go and the object to remain fully seated.

**The later picture deserves caution.** After seeing the first results, we kept the first five pictures and switched the sixth to the last valid row. We also changed “equally spaced” to “time-ordered” in the instructions. The three later runs matched 70, 69, and 69 labels. The majority matched all 70 on these same two tasks. Later pictures could reveal how operators end a recording. A high score here cannot justify automatic approval or establish performance on another setup.

These are reanalyses of other people's recordings and new AI judgments. Nightbench ran no physical trials, simulation, or training for this study. Next, test on recordings from a different lab that separately mark the start of the reset, including attempts where an object falls after a brief success.

## Reproduction and credit

[attempts.csv](attempts.csv) holds the derived measurements and saved votes. The first two IDs after the task are the export and source episode numbers. Lengths count rows. The flags use 1 for detected reopening. Each vote column contains three sessions in order. Lowercase means uncertain. For the checklist, each session gives three letters. See the [review prompts](prompts.md). For the original six pictures, we sampled the side view at `round((policy_steps - 1) * i / 5)` for i from 0 to 5. The later comparison used `valid_steps - 1` for the sixth picture. Recounting the votes does not rerun the AI. The vote records do not identify a frozen model version.

To verify the gripper comparison from the pinned public files, run the following from this directory in a separate Python 3.12 environment. Use an empty cache outside the repository.

```sh
python -m pip install numpy==2.3.5 pandas==2.2.3 pyarrow==22.0.0
python verify.py --fetch ~/.cache/nightbench-review-endpoints
python verify.py ~/.cache/nightbench-review-endpoints
```

The first run fetches [pinned data files](sources.json) and two upstream Python files. The verifier checks SHA-256 digests before executing the named functions in [verify.py](verify.py). The second run works offline. It checks source IDs, outcomes, episode boundaries, and both flags across 24,181 rows. It does not download video, weights, or private data.

- [Marker export](https://huggingface.co/datasets/mulligan/real-marker-d2-r00-eval-b01-baseline-dp-policy-rollouts/tree/4db234d3967a3b285a3018c1e634d3a586b4a331) and [original evaluation](https://huggingface.co/datasets/mulligan/real-marker-d2-r00-eval/tree/7a36afcd5632076a7a007fe3978d28dffb38e979)
- [Nut export](https://huggingface.co/datasets/mulligan/real-square-d2-r02-eval-b01-mulligan-dp-policy-rollouts/tree/3aa8b9644afb4468be7c0d67feb06f2895e445b4) and [original evaluation](https://huggingface.co/datasets/mulligan/real-square-d2-r02-eval/tree/1bff2e537f531447b67565fee11e386521d511a1)
- [Mulligan paper](https://mulligan.page/assets/paper.pdf#page=34) and task settings for [marker](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/real/stage_specs/marker_d2.py) and [nut](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/real/stage_specs/square_d2.py)
