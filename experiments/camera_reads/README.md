# The wrist video opened. Four demonstrations still failed.

[Run Inspect locally](../../INSPECT.md#check-the-pictures-for-specific-commands) · [Saved read report](wrist.json) · [Pinned source files](source.json)

A demonstration pairs each command with the pictures available to the robot. Several demonstrations may share a video. A camera on the table and one on the wrist may switch to new files at different times. Checking only the beginning of a file can miss a problem.

## Which commands failed?

In the [SO-101 generalist release](https://huggingface.co/datasets/arash2060/so101-generalist-pretrain-v1/tree/d9fd943b692b8c10ad07017377f65162a9d3d661), the publisher already documents problems with the base camera. Both training lists exclude episodes 250–269 and retain 270–273. The base camera changes files at 270. The left wrist changes at 274.

We ran the packaged Inspect code on these six selected episodes using local public data. Each decoder requested each left-wrist picture separately at its stored row time plus the camera offset. Both failed on exactly the same 2,498 requests and loaded the following 911. The first failing query was at 818.8 seconds in a file that opened at zero. The left-wrist mask was 1 throughout the failing ranges.

| Episode | Command rows, inclusive | Left wrist | Both readers |
|---|---|---|---|
| 270 | 74,645–75,100 | file 001 | 456 failed |
| 271 | 75,101–75,511 | file 001 | 411 failed |
| 272 | 75,512–75,980 | file 001 | 469 failed |
| 273 | 75,981–77,142 | file 001 | 1,162 failed |
| 274–275 | 77,143–78,053 | file 002 | 911 loaded |

**What a builder can try.** Check the file and offsets first. For a job that requires this view, get a verified re-export or leave just the affected episodes out of a copy of the training list. Keep the originals. For a job using only the base camera, make sure the loader actually skips unused views.

In separate checks, exact seeking in TorchCodec recovered none of the 2,498. We also sampled the first, middle, and last commands of these six episodes through PyTorch DataLoader. A reader restricted in memory to the base camera loaded 18/18. Adding the left wrist loaded 6/18, all in 274–275. The stock three-view reader also encountered errors on the right wrist even though its mask was zero. We did not run the publisher’s custom training reader. The reproduction below covers the two direct readers on the left wrist only.

## Reproduce the wrist reads

Linux CPU, Python 3.12, LeRobot 0.7.1, DuckDB 2.0.1, PyAV 15.1.0, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, TorchCodec 0.7.0, and FFmpeg shared libraries. Use a compatible environment and install Nightbench from this checkout. The base Inspect installation alone does not install LeRobot. Run these commands from the repository root.

Download the paths in [source.json](source.json) from the pinned dataset above, keeping the directories intact. Only the neighboring controls require file-002.mp4, about 516 MB. The script checks the file digests, split membership, failure ranges, and reader results. It never downloads, edits, or deletes recordings.

```sh
python experiments/camera_reads/reproduce.py ./local-copy
python experiments/camera_reads/reproduce.py ./local-copy --controls
nightbench inspect ./local-copy --verify-reads 270 271 272 273 --read-cameras left_wrist_0_rgb
```

## Readable clips with a short-looking duration

The earlier video sample skipped eight standalone clips across the first four [SO-100 bowl attempts](https://huggingface.co/datasets/Kavin60606/so100_bowl_train/tree/c22b0f0018ebbad923ec7d732ca6cb575dba78f0) when explicitly selected. The end marked the final picture. Rechecking the same selection with the stricter count and timestamp conditions decoded 1,724 pictures, with two identical neighboring pairs to review. On [another publisher’s episode 0](https://huggingface.co/datasets/gpudad/so101_pick_cube_chunked/tree/e123f74b755f16f54bdb9d629cbc7cc2dc9426b0), all three clips became readable to Inspect, covering 903 pictures with no adjacent repeats. These were fresh PyAV checks on selected stored files. All episode metadata was retained to check file sharing. We fixed the sample indices for the first four bowl attempts instead of evenly spacing them. [Regression tests](../../tests/test_inspect_video.py) cover missing frames, extra pictures, timestamp drift, and shared files.

## When two clips share a picture

We [withdrew our earlier blanket rejection](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7937652957). It passed [synthetic regression tests](../upstream_data_verification/) but would reject 550 of 600 [deliberately sliced sorting clips](https://huggingface.co/datasets/usvz-ccu/so101_sort_600/blob/c745ae5205ca6f4f77c4d3039a6dc937d7316b4e/meta/split_order.json). Episodes 267 and 515 share 50 consecutive actions and both views. A stricter rule that targets touching cuts let all 600 through. It also missed the suspicious query between [episodes 12 and 13](https://huggingface.co/datasets/DecisionFacts/Physical_AI_SO101_Pipe_And_Joint_Sorting_Task/tree/a7fc934d00e646464672ac2b6f59038b89620b44) after we artificially extended only the declared end by one frame.

[Saved validator counts](calibration.json) group the two calibration sets as 27 and 32 and sorting as 100. Of 59 previously flagged boundaries (multi and single), the PR rejected 37 and our two extensions rejected all 59. [Selected DataLoader probes](boundary_windows.json) used LeRobot 0.7.1 with the pinned PR reader or candidate modules substituted. They did not decode the whole calibration set.

These are targeted software checks. A read can succeed with the wrong picture. A failure can reflect the offset or reader. These counts say nothing about prevalence, training quality, or physical task success.
