# Nightbench Inspect

**Which recordings should I inspect before training?** A robot learning by imitation sees examples of what to do in a particular scene. If a picture is missing, a perfectly valid command can come with the wrong scene. Inspect points to places worth opening in your video player.

[Try the numbered pictures](https://rumirobotics.com/inspect/) · [See the three-tool comparison](experiments/inspect_comparison/) · [More Nightbench tools](TOOLS.md)

[Try one problem at a time, require check coverage or set up GitHub Actions](CHECK.md)

## Run the check

Use a Python 3.10+ virtual environment. From an existing checkout you can install with `python -m pip install '.[video]'`. Otherwise run the first line below. The second line uses temporary synthetic data and has no camera files.

```sh
python -m pip install 'nightbench-split-check[video] @ https://github.com/H-Brian/nightbench/archive/dc41db9e0f25b6d106eea588969554c49f373b62.zip'
nightbench inspect --demo
```

Choose **one** of these examples for a local LeRobot v3 folder. Use the directory containing `meta/info.json`. No uploads, model weights, graphics card or connected robot are needed. The checks leave the original files alone.

```sh
# Read recording times, statistics and movements without opening the videos.
nightbench inspect ./my-dataset

# Also sample pictures. Use your own view names, wrist first.
nightbench inspect ./my-dataset --video --views wrist front

# Include model camera names and a proposed split. Save a detailed report.
nightbench inspect ./my-dataset --video --sample 5 --model ./checkpoint --split split.json --format json > review.json
```

The optional split file lists episode numbers, for example `{"train":[0,2],"evaluation":[1]}`. An episode is one recorded demonstration. Unassigned episodes are counted separately.

## Check the pictures for specific commands

If training stops on a camera read, start with that episode and a neighboring one. An episode is one recorded attempt. The command rows are numbered across the dataset, starting at zero. A video can open normally and still fail at the time the arm is supposed to move.

This optional mode runs separately from the general scan. Use a local Python 3.12 environment with Nightbench, LeRobot 0.7.1, PyAV and a TorchCodec build compatible with your PyTorch and FFmpeg versions. See the [tested versions and public example](experiments/camera_reads/). The normal Inspect command does not need LeRobot.

```sh
# Change the numbers and camera name to match your local files.
nightbench inspect ./my-dataset --verify-reads 7 8 --read-cameras wrist
nightbench inspect ./my-dataset --verify-reads 7 8 --format json --fail-on-review
```

Inspect asks both readers for one image at a time using each stored command time plus the camera’s start offset. It checks the selected views even when their mask is zero. Some loaders request those pictures anyway. It does not execute a model, apply training transforms or reproduce your entire training job.

| Result | What to try first |
|---|---|
| Only one reader fails | Try the working reader on a real training batch. Keep the recording. |
| Both fail | Check the file and camera offset for the reported rows. If that view is required, obtain a verified export or omit just those episodes from a copy of the training list and test a batch. |
| A view is unused | Confirm the loader skips the view. A mask alone may do nothing until after decoding. |
| A file or reader is unavailable | Restore the file or install the missing reader. Coverage stays uncertain, even if one reader works. |
| Both read successfully | The pictures loaded. Verify the scene and its timing separately if there are other reasons for concern. |

Supply the full v3 episode table and only the needed local data and video shards, in the standard layout. Use 1–32 distinct episode IDs, up to eight RGB views and at most 10,000 picture requests. Omit `--read-cameras` for all views. Each request may require a separate seek. The text report shows up to ten ranges. JSON includes them all with camera, relative file, episode, inclusive rows, first query time in seconds, mask if available and decoder results. The dataset totals in the heading describe the source. Check `checked` against `requested` for coverage. Stored-time checks can run when nominal camera rates disagree, because they do not generate request times from those rates.

### What if the duration looks one picture short?

Some standalone videos list the time of the last picture as the end. With `--video`, Inspect can review these when one episode uses the file, it starts at zero, the command and picture counts agree, and command, packet and decoded picture times match the expected clock within 0.0001 seconds. The duration warning remains visible. A shared file or a missing picture cannot use this exception. [See the controls](experiments/camera_reads/#readable-clips-with-a-short-looking-duration).

## After trimming or merging recordings

The [experimental camera timing review](experiments/merge_intervals/) checks the actual presentation times in conventional local LeRobot v3 MP4s against each command’s stored time. From a checkout with Python 3.12, PyAV 15.1.0 and PyArrow 22.0.0:

```sh
python experiments/merge_intervals/review.py ./my-dataset
```

A timestamp match does not prove that the picture is right. Replay flagged rows with your training decoder and compare against the original recordings. On LeRobot 0.7.1, keeping videos separate (`concatenate_videos=False`) preserved both views and all commands in our deliberately mixed-clock joins. The [study](experiments/merge_intervals/) also shows why a failed trim or extra footage need not invalidate the commands. This prototype is separate from the installed Inspect command.

## Read the result

| Status | What to do |
|---|---|
| REVIEW | Inspect the example and the original recording. Some legitimate recordings produce the same signal. |
| UNCERTAIN | Look at the coverage and compare the clips by eye. There was too little evidence or the checks disagreed. |
| CLEAR | The specific check found no signal in the part it examined. |
| SKIPPED | See what was missing or which option to supply. |
| ERROR | Fix the input or configuration and rerun. Invalid files can also stop the run before a report is available. |

The JSON report includes one row per check. For example, `repeated_frames.details.clips` within the corresponding row gives the camera, episode and first repeated picture counted from zero. Inspect that point **and the lead-up**. A later repeat can hide an earlier loss.

### What each check can tell you

| Check | What Nightbench looks for | How to follow up |
|---|---|---|
| Video duration | The declared span is short by at least half a frame for the number of rows. The last requested picture might fall inside the next episode. | Check both sides of the boundary and the recording log. Some exporters count the last timestamp inclusively. This check uses metadata alone. |
| Constant channels | A sensor or command never changes, but the saved standard deviation is positive. | Recompute the statistics with higher precision. Scaling by a tiny spread can magnify small changes. Inspect the model’s actual preprocessing. |
| Wrist camera | The supposed wrist view shows less movement than the fixed view across three sampling schedules. | Play both clips. A moving background or a nearly stationary arm can fool this comparison. |
| Repeated pictures | Two consecutive decoded pictures have exactly the same RGB values in a sampled clip. | Check for a pause, buffering or a recording warning. Compression can conceal a repeat. |
| Repeated movements | A complete sequence of recorded states and commands occurs again after conversion to float32. | Check labels and weights before excluding copies. [Mix](MIX.md) compares multiple datasets. |
| Shared video intervals | Episodes refer to overlapping time ranges in one camera file. | Keep related examples together when testing. Copies in other files can escape this check. |
| Train/test overlap | Training and evaluation share episode IDs, complete motions or linked video intervals. | Check the proposed split. Short spans or missing inputs can leave this uncertain. For exact matches at clip edges use [the separate split checker](TOOLS.md#check-a-split). |
| Model camera names | Names in the dataset differ from `config.json` input features after a saved rename map, or two names collide. | Confirm the publisher’s camera setup. A spare name alone is no reason to [add a black picture](experiments/camera_slots/). Matching names do not establish how the model was trained. |

## Coverage and automation

- Supply v3 episode Parquet files in `meta/episodes/` for timing and video checks. For movement checks supply complete `data/` Parquet files with `observation.state` and `action`. The constant check expects float32 vectors and global counts in `meta/stats.json`. A partial download can leave checks unavailable. Review the report before relying on it.
- With `--video`, PyAV decodes up to three evenly spaced episodes by default. Set `--sample` from 1 to 32. The standard v3 MP4 layout, a common frame rate, timed frames and spans of 2–3,600 frames are required. Scanning numeric rows still covers the whole local dataset. Runtime depends on its size and video resolution.
- Up to eight camera tracks are sampled. Use `--views WRIST FIXED` to select just two, by full key or without the `observation.images.` prefix. Without it, the motion comparison needs one unambiguous wrist name and one fixed name. It compares changes on a 16 × 12 pixel grid with 3, 5 and 9 pictures per view. It needs at least 10 frames per clip. It never changes camera labels.
- `--model` reads local configuration only. It supports a single saved rename map in `policy_preprocessor.json`. Multiple maps need manual review. The check cannot see training-time overrides.
- A completed report exits **0** by default, including when it shows warnings. With `--fail-on-review`, exit **1** means review or uncertainty, or that the requested repeat check with `--video` or camera comparison with `--views` was skipped. Errors exit **2**. Other skipped checks are optional by default. Add `--require timing duplicates` to exit **1** unless both checks clear. In JSON, `coverage.unmet` lists required checks that failed to clear, including absent ones. See [the CI guide](CHECK.md) for selecting checks and interpreting the result.

## Why a warning needs a person

We numbered images in synthetic recordings and checked what LeRobot 0.7.1 actually put in a training batch. Only the known image numbers let us count incorrect pairs.

| Recording | Commands with the wrong picture | What Inspect saw |
|---|---:|---|
| Original | 0 of 40 | No timing or repeat alert |
| Drop picture 6 | 34 of 40 | A short video and a neighboring recording at risk |
| Drop 6, repeat 30 | 24 of 40 | Normal length and a repeat at 30 |
| Genuine pause | 0 of 40 | Normal length and a repeat at 30 |

[Three tools on eight cases](experiments/inspect_comparison/) compares the different thresholds used by Nightbench, lerobot-doctor and lerobot-dataset-lint. The [earlier recorder test](experiments/video_boundary/) lost a picture later in the recording and produced 9 wrong pairs. Neither test measures how often this happens in the wild.

On three public datasets the packaged check reproduced [15 positive saved spreads across 51 constant channels](experiments/action_replay/#follow-up-on-current-source). The [wrist camera study](experiments/camera_sampling/) covers just three setups. Clips from a single setup are related.

**Does a one-frame shift make predictions worse?** In a [separate replay of a released SO-101 model](experiments/camera_slots/LAG.md), we intentionally advanced the top picture by one frame. Arm prediction error rose in five of ten examples and fell in five. We ran no training or physical trials. A clean report cannot establish correct alignment, and a warning cannot predict pickup success.
