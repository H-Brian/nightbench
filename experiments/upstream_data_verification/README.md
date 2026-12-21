# Can a robot training reader trust its camera and command pairs?

Rumi Robotics / Nightbench · 21 December 2026

A robot learns by associating its camera images with recorded commands. If an image is missing or shifted, a training batch can contain a picture from a different command, or even a different recording. We tested a narrow reader guard, verified export of real public recordings, and examined a different robotics data format. These are software and data integrity checks, not training or hardware trials.

## Decision

1. **Keep, contribute upstream:** the shared-video boundary regression on LeRobot PR #4989. Candidate v2 includes production patch and four native regression cases, plus a deeper separate integration sweep. It applies cleanly to the pinned test merge and dry-runs on the pinned PR head; only the test merge received the full run. Coordinate with the author and gangj277, not a competing PR. See the upstream [discussion and independent reproduction](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929). The candidate is a proposed contribution, not an accepted upstream fix.
2. **Keep the evidence, discuss a separate editor change:** public recordings validate that an opt-in export can preserve what the existing reader returns, including otherwise-unexportable episodes. Do not silently adjust metadata or automatically repair data. An explicit lossless or readback-verified mode should be discussed upstream. Default editing may re-encode, so don't promise bit identity.
3. **New research lead:** Meta's Robo-JEPA converted-data loader (a different project and storage format) also accepts synthetically misaligned camera/action data. Cheap count checks catch some, but not all, misalignment. The useful niche is deterministic, read-only data contracts across formats, with actual reader behavior and evidence of missed/wrong samples. Need real-data prevalence and competing validators before a product decision.

## 1. Shared file regression

Main 7b8becc3678ce997f3ed942d2f46db538642b266 and PR head e1535ae29df11a53c48fc44569948bf9e23a791e remained unchanged on Dec 21. Test merge 9d35b87657a0cd3cdabac54606fab9943cce281f. Previous sprint's actual forced encoder overflow reproduction is credited to H-Brian and independent confirmation by gangj277 in PR #4989. This round generated fresh numbered two-camera synthetic fixtures before repeating them across versions. One-drop queue overflow was real within synthetic recording; other layouts deliberately move files, edit timestamps or re-encode known markers.

18 selected-episode/recording-layout cases x 2 actual decoder backends (PyAV/TorchCodec) x 2 delta/no-delta settings = 72 configurations per version. Six fixed read indices in each accepted configuration; no claim all rows scanned. Clean cases include mixed physical file ordering, chunk isolation, broad tolerance, inclusive standalone end, unaffected sibling. Expected ambiguous/crossing cases include one dropped frame, mixed camera storage, actual timestamp at next episode (not inferred solely from row count), near-boundary within tolerance, reverse physical order, and identical start timestamps. Equal starts are ambiguous even if one episode's pictures happen to be correct, hence refuse both.

| Revision | Intended rejections / 28 | Controls accepted / 44 | Correct sampled control reads / 264 |
|---|---:|---:|---:|
| Unmodified test merge | 0 | 44 | 264 |
| Sprint 01 candidate | 24 | 44 | 264 |
| Sprint 02 candidate | 28 | 44 | 264 |

The first candidate failed to reject the second of two episodes with identical starts in the same camera file; all six sampled rows in that selection returned the wrong top-camera pictures, on both backends, in both delta modes. Resolve the ambiguity for both. The candidate avoids timestamp aggregation for datasets without videos. This is a conservative metadata boundary guard, NOT a guarantee of complete image identity; no interior-drop repair, no cross-camera alignment proof. An unselected episode can still have other corruption. Edge PTS/tolerance policies, remote storage, Lance reader, clocks, large-table performance and full upstream suite remain untested. Candidate accepts both full public datasets (75 episodes, 20,783 rows loaded as metadata/data; not a full media read).

Native upstream DatasetReader test file: 33 original tests passed; new four test parameterizations on the unpatched test merge gave 3 failures and one pass (the unaffected sibling). With v2, all 37 passed. Ruff format and lint clean. Patch dry-run applied to PR head as well; no full head-only test run. Local CPU, genuine readers, no training or physical hardware.

## 2. Real-data editing/export

Public files were downloaded fresh using the pinned manifests with SHA256 and byte counts, not saved in this bundle. First dataset [box cutter tray](https://huggingface.co/datasets/manavgoel4/molmo_act2_boxcutter_tray/tree/0b2c9bf13f243039c013e60a8dd4b5e3a9e22836), prior known three surplus-interval episodes; second [eraser](https://huggingface.co/datasets/makermods/eraser_place_unblurry_real/tree/325b5699c85050a970aac4756da7689b098299a2), 25 clean interval lengths. Actual decoder PTS (not just packet counts), sorted uniqueness and each command's timestamp/ordinal match were verified. Only selected episode exports tested; no claim true hardware timing or camera/action semantic correctness.

| Episode | Commands | Surplus video pictures per view | Stock deletion/export | Explicit verified export |
|---|---:|---:|---|---|
| Box 17 | 188 | 27 | fails length assertion | all 188 actions + both views exactly equal |
| Box 35 | 208 | 20 | fails length assertion | all 208 actions + both views exactly equal |
| Box 41 | 179 | 23 | fails length assertion | default re-encode: all actions and top equal; wrist average absolute normalized intensity difference 0.002324, none bit-identical |
| Box 41 lossless retry | 179 | 23 | same stock issue | all 179 actions + both views exactly equal |
| Eraser 0 | 432 | 0 | succeeds | all 432 actions + both views exactly equal |

For the prototype, only after the decoded timing proof, modify the copy's retained episode end to the already-read range; use the actual delete_episodes editor. Compare every exported row's action and both decoded camera tensors against original (TorchCodec, no delta windows; not independent physical synchronization). The lossless retry uses explicit H.264 CRF=0 on a new work copy; no claim this generalizes to other codecs or re-encodings. The initial compression difference is meaningful: ordinary export is not guaranteed bit-identical. Result: 575 otherwise-unexportable rows could be preserved exactly in these specific recordings with the appropriate setting and verification, plus 432 normal control rows. Scratch copies are NOT a safe supported auto-repair tool or a patch. Time proof doesn't distinguish content swaps, as witnessed in sprint 01. For users needing only a filtered training dataset, read-time selection remains least disruptive.

## 3. Outside LeRobot: Robo-JEPA
Pinned facebookresearch/robo_jepa f93106f5f4a451fd526d51778aa8ab7c852eb824. Read docs and source, then ran the actual standalone RobotVideoDataset with local HDF5, two generated H.264 streams, explicit DROID-style action_key layout (synthetic, not actual DROID data), identity spatial transform (only scale/transpose), 30 Hz, 16-frame windows, 20 fixed seeds per case. There are 15 valid action/frame pairs per returned sample because the final mask is zero. Starts can overlap across seeds, so counts are repeated sampled pairs, NOT independent observations, nor real prevalence or robot performance. The generated cameras have independently encoded ordinal labels, with controls of tail truncation and count-neutral reordering.

| Fixture | Wrong valid sampled pairs / 300 | Windows with any wrong pair / 20 | State/video count warning |
|---|---:|---:|---|
| Clean | 0 | 0 | no |
| One wrist picture removed in interior, continuous clock | 275 | 20 | yes |
| One wrist picture removed at tail | 0 | 0 | yes |
| Two internal wrist pictures swapped | 22 | 12 | no |

Top camera correct in all cases, all 80 reader calls returned without recorded errors. Tail drop not proved universally harmless; the sampled windows never use the removed last picture. Count rule flags harmless sampled tail case, misses count-neutral swap; it is an inspection notice not an automatic repair or proof. No real Robo-JEPA dataset was scanned. Initial probe had incorrect tuple indices (80 harness errors); fixed against source and reran all 80 calls successfully. Only corrected results saved. This is expected in an ordinal reader when observations become misaligned before loading, but the actual training loader still accepts them. No claim of a novel general synchronization problem. Related docs explain the per-episode HDF5/video format and action chunking. Existing upstream issue-list page had four entries, no related text match on those entries; no assertion nobody else has found it. Competition includes data doctor/linters, data conversion and synchronization libraries. Need validate actual frequency and legitimate length conventions before proposing even a count-check PR. Data contract may allow T+1 state or image arrays; don't hardcode synthetic state/video equality universally.

Sources:
- https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929 — independent reproduction and prior upstream PR.
- https://github.com/huggingface/lerobot/pull/4989#issuecomment-7886715152 — original report.
- https://github.com/huggingface/lerobot/blob/7b8becc3678ce997f3ed942d2f46db538642b266/src/lerobot/datasets/dataset_tools.py#L948-L952 — duration assertion.
- https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/app/robo_jepa/datasets/robot_video_dataset.py — pinned actual ordinal reader.
- https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/docs/data.md — format.
- https://github.com/jashshah999/lerobot-doctor — existing data diagnostics.
- https://droid-dataset.github.io/ — real dataset collection and calibration context; no real DROID media sampled.

## Reproduction
CPU Python 3.12 with installed requirements.txt; install torch and torchvision +cpu first from the public PyTorch CPU wheel index. TorchCodec needs FFmpeg 7.1 shared libraries; PyAV must support H264. run.sh fetches and checks source archive/digests and pinned public media hashes, then builds synthetic files and uses fresh scratch. The wrapper has been syntax checked; individual component runs were performed in the existing environment; not a clean install/end-to-end rerun. Native tests use exact source trees and existing fixtures. JSON includes derived local synthetic markers, counts and real-data aggregate metrics, no third-party data/weights. No physical hardware or trained policy outcomes were measured.
