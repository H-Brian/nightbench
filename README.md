# Nightbench

**Nightbench tests how the examples you give a robot change what it learns.** You can check your own recordings for overlap or explore experiments that show when a data problem actually changes a robot’s performance.

[Explore the findings](evidence/README.md) · [Try the data checker](https://huggingface.co/spaces/H-Brian/nightbench) · [Learn how training works](#how-does-a-robot-learn-to-pick-up-a-cube) · [Run a check](#which-tool-should-i-use)

## Where should you put the cube for the next four pickups?

**New experiment · SO-101 in simulation.** Suppose you’ve already recorded eight pickups. With time for four more, should you place the cube at random, spread the four positions evenly or fill gaps in the distances you’ve tried?

| Four extra recordings | Successful simulated lifts |
| --- | ---: |
| Random placements | 1,813 of 1,920 (94.4%) |
| Evenly spaced distances | 1,886 of 1,920 (98.2%) |
| Fill gaps in earlier recordings | 1,888 of 1,920 (98.3%) |

**Try even spacing first.** The personalized plan beat random by 75 lifts, but its two-lift lead over even spacing was inconclusive. Even spacing won in a separate comparison using archived demonstrations. The simulated student was given the cube’s position. We haven’t tested this advice on a physical arm or with a camera model.

[Try the planner in the Space](https://huggingface.co/spaces/H-Brian/nightbench) · [Download the offline planner](https://raw.githubusercontent.com/H-Brian/nightbench/main/experiments/so101-next/Nightbench-Next.html) · [Watch two matched trials](experiments/so101-next/Nightbench-Next.mp4) · [See the code and results](experiments/so101-next/)

Enter the distances you’ve recorded and your preferred working range. The planner gives you a printable checklist with a ruler. It needs no model or success labels. [Browse the other experimental reports](experiments/).

## Would you train on all 640 attempts or keep the best 160?

We trained a simulated robot arm to push a cube to a target by copying recorded attempts, called demonstrations. Then we tried each trained model on the same new starting positions. All groups got the same number of training steps.

| Examples used for practice | Reached the target |
| --- | ---: |
| 160 picked at random | 32.8% |
| All 640 available attempts | 39.6% |
| 160 sampled from the same stages as the best attempts | 54.6% |
| 160 with the highest recorded scores | **61.1%** |

The later recordings generally had better scores. Almost 95% of the top attempts came from the later half of the collection. Sampling from the same stages captured much of the improvement. **If your demonstrations improved as you collected them, try a simple comparison like this before throwing any away.**

These numbers cover ten training runs per group on the same 80 layouts, all in simulation. A hit means the cube got within 5 cm of the target after any of 25 moves. The best group reached the target more often even though it copied the recorded commands less accurately. [See the xArm results, controls and uncertainty](evidence/xarm/README.md).

## What else can change the answer?

- **The starting scene.** [Two different attempts to move a can](evidence/sources/README.md#paired-can-attempts) can start in the same scene. Tiny rounding differences hid 16 of 100 likely pairs in a Stanford dataset.
- **The test videos.** Models recognized attempts better if a copy was in training. [The winning model changed on xArm but stayed the same on PushT.](evidence/leakage/README.md)
- **The success rule.** The same controller scored differently in two simulators. [Change how close the cube must finish](evidence/README.md#try-it-in-a-minute) and see what happens.
- **The way data is prepared.** [Four arm datasets](evidence/scaling/README.md) show why giving training a peek at test data can change a calculation while barely moving the average score.

Each [finding](evidence/README.md) says what was measured, where it applies and how to check it. Some are new experiments. Others are checks of published numbers or model settings. Our [exploratory SO-101 studies](experiments/) look at the related challenge of grasping and lifting an object.

## How does a robot learn to pick up a cube?

Imagine a robot arm reaching for a cube. Its gripper is still a few inches above the table. Should it close now or move lower?

One way to teach the arm is to show it. You steer it down, close the gripper around the cube, lift it and drop it into a bowl. Then you move the cube to a different spot and try again. Each recorded attempt is a **demonstration**, also called an **episode**.

### What gets recorded?

Each **frame** captures a moment in the attempt. Here’s what the robot’s recording might contain just as you grasp the cube.

- **Camera image** — the cube sits between the gripper’s fingers.
- **State** — the angles of the arm’s joints and how far apart the fingers are.
- **Action** — the command you send to close the fingers.

At 30 frames per second, a ten-second attempt produces 300 frames. That’s still **one attempt** to pick up the cube.

### What happens during training?

A computer program called a **model** practices predicting the next command from the camera image and the robot’s state. Suppose it predicts “close” while the gripper is still above the cube. Your recorded command was “move lower.” The training software uses that difference to adjust the model.

Learning from demonstrations this way is called **imitation learning**. After training, the arm takes a small step, checks the camera and joint readings again, and chooses its next move. The rule it learned for choosing what to do is called a **policy**. The goal is to pick up the cube even when someone puts it in a new spot.

## Why check the data first?

A collection of recorded attempts is a **dataset**. You can [record your own with LeRobot](https://huggingface.co/docs/lerobot/il_robots), an open-source robotics toolkit, or use a simulator to record a virtual arm. You can also download datasets from other builders. Two downloads with different names can contain the same attempts.

**Extra practice can crowd out variety.** If you choose episodes at random, a recording that appears twice gets twice as many chances to teach the model. You might give the arm more practice picking up a cube on the left when you wanted more examples on the right.

**A familiar test can inflate the score.** Builders usually set some recordings aside to test how well the model predicts commands on examples it hasn’t seen. That division into training and test data is called a **split**. If the same attempt turns up on both sides, the model can score well on a movement it already practiced. This is **test leakage**. A high score on those recordings tells you less about how the arm will do on a fresh attempt.

## How 800 entries became 551 distinct movements

Two [cube-to-bowl simulation datasets](MIX.md#try-the-real-examples) each listed 400 episodes. Nightbench compared the joint positions and commands, step by step, and found **551 distinct movements across 800 entries**.

The second collection added 151 movements. Its other 249 matched the first collection, sometimes under different episode numbers. The publisher’s records confirmed every match.

[Open the cube example](https://huggingface.co/spaces/H-Brian/nightbench) and choose **Only in B** to see what the second collection adds. Repeated movements can still have useful camera angles or instructions. Nightbench shows you the evidence and leaves your data untouched.

## Which tool should I use?

| Your question | Start here | What it checks |
|---|---|---|
| What will another dataset add? | [Mix](MIX.md) | Compares the robot’s positions and commands from start to finish. Shows which whole episodes repeat and how often they would be sampled. |
| Is my test set already in another collection? | [Mix with a test set](MIX.md#start-with-local-files) | Lists test episodes whose complete motion also appears in training. |
| Did I cut one recording into overlapping clips? | [Split checker](#check-a-split) | Looks for clips in one dataset that use the same video frames or share an exact sequence of movements at their edges. |

You can try a browser example without installing anything. For private files or larger collections, the steps below run on your computer. You do not need a robot or a graphics card.

## Try it with three synthetic clips

The demo makes three small, artificial clips and shows you what an overlap looks like. To run it, install Python 3.10 or newer. If you use Git, run these commands in your terminal. If you already have the project folder, start with the install command inside it.

```sh
git clone https://github.com/H-Brian/nightbench.git
cd nightbench
python -m pip install .
nightbench demo
```

Episodes 0 and 1 share ten frames. Episode 0 is in training and episode 1 is in the test, so the report flags episode 1. Episode 2 is unrelated. The report uses JSON, a text format that pairs each result with a label. Here are the key lines.

```json
{
  "overlapping_pairs": 1,
  "groups": [[0, 1], [2]],
  "assessment": {
    "directly_overlapping_pairs": [[0, 1]],
    "evaluation_connected_to_training": [1]
  }
}
```

## Compare datasets with Mix

In the cube example, each of the 249 shared movements appears twice. If you choose randomly from all 800 episodes, those movements account for 498 of 800 choices, or **62.25%**. If each distinct movement counts once, their share drops to **45.19%**.

Try the [pinned verification example](examples/verify_mix.py) from the repository root after installing Nightbench. It downloads about 63 MB of public files, checks the simulation releases and tests two sorting splits.

```sh
python examples/verify_mix.py
```

For your own data, replace the example folders with local dataset roots.

```sh
nightbench mix ./collection-a ./collection-b --format text --csv review.csv
nightbench mix ./training --evaluation ./validation --fail-on-overlap > report.json
```

Mix is an experimental, read-only tool. The same motion can carry different instructions, camera views or rewards. Review the evidence before removing anything. The [Mix guide](MIX.md) covers pinned Hugging Face inputs, CSV review lists, interpretation and limits.

## Check a split

Use this when you know which episodes you plan to train on and which ones you plan to test. Create a text file named `split.json` with the episode numbers from your dataset. In this example, episodes 0 and 2 go into training. Episode 1 is the test.

```json
{"train": [0, 2], "evaluation": [1]}
```

```sh
nightbench check /path/to/dataset --split split.json > report.json
```

Each folder contains files describing the recordings. These descriptions are called **metadata**. The default check needs only `meta/info.json` and the complete `meta/episodes/` directory of a LeRobot v3 dataset. Give it the dataset root. Omit `--split` to inspect the entire collection for possible overlap.

| Method | What it looks for | Inputs |
|---|---|---|
| `--method video` | Shared intervals within the same camera, chunk and video file | Episode metadata and a common frame rate |
| `--method motion` | An exact, nonconstant sequence at the end of one clip and start of another | Complete `data/` Parquet files plus `meta/info.json` |
| `--method both` | The union of those links, with evidence for each method | Both sets of inputs |

For motion matching, frame numbers must start at 0 and increase by 1 without gaps in each episode. The positions and commands must be lists of finite 32-bit floating-point numbers in `observation.state` and `action`. It holds numeric trajectories in memory. The default minimum is nine consecutive rows. Set `--minimum` to change it. The scanner excludes matches that consume an entire clip.

### Interpret the report

- `same_episode` identifies IDs explicitly listed on both sides.
- `directly_overlapping_pairs` identifies pairs spanning the split. Look up each pair under `links` for the camera and frame range, or the direction and length of the matching motion. Frame ranges include the start and exclude the end.
- `evaluation_connected_to_training` also includes indirect connections. If A overlaps B and B overlaps C, A and C belong to one suggested group. They may share no frames directly.
- `unassigned_count` counts IDs missing from both lists. The scanner forms groups across the whole dataset, including unassigned clips.

For a candidate replacement split, use the following command. The evaluation fraction is approximate. It keeps linked clips together and never changes your dataset. Review task coverage and source IDs before using the proposed lists.

```sh
nightbench check /path/to/dataset --method both --fraction 0.2 --seed 101
```

For an automated check, add `--fail-on-overlap` with `--split`. The command returns 1 when a test episode is connected to training, including direct ID reuse. A completed scan otherwise returns 0. Invalid or incomplete inputs return 2.

## What the checker misses

**Zero matches cannot establish that recordings are independent.** Adjacent cuts, gaps, re-encoding, changed numeric precision and missing provenance can hide shared sources. Repeated scripted motion can also create misleading connections. Prefer trustworthy source IDs when available.

Two development examples illustrate the difference.

| Collection | Clips | Direct pairs by video | Direct pairs by motion | Known source recordings |
|---|---:|---:|---:|---:|
| [SO-101 sorting](https://huggingface.co/datasets/usvz-ccu/so101_sort_600/tree/c745ae5205ca6f4f77c4d3039a6dc937d7316b4e) | 600 | 550 | 550 | 50 |
| [Cube into mug](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1) | 300 | 0 | 0 | 50 |

On sorting, each method recovered all 50 groups in the publisher’s source map. The nine-frame threshold was chosen after inspecting this collection. The publisher kept a complete recording together for validation. The check illustrates a risk when creating a new split. On the mug data, the publisher's source map is essential because both methods missed those connections.

To reproduce the sorting comparison, run the optional example below. It downloads four pinned public files (about 7 MB) into a temporary directory, verifies their digests and compares the inferred groups to the publisher's map. The sorting example downloads the source files as needed.

```sh
python examples/verify_sorting.py
```

## Where to find things

- [Mix guide](MIX.md) explains the comparison results, downloads and limits.
- [Examples](examples/) let you repeat the checks on specific public dataset versions.
- [Python source](nightbench/) contains the commands and the matching logic. Start with [cli.py](nightbench/cli.py) to see how each command runs.
- [Tests](tests/) use small artificial datasets to check the results without downloading anything.

## Contributing

If the checker misses a join or groups unrelated clips, please open an issue with the method, expected grouping and a small synthetic example or a public dataset revision. Please leave private demonstrations and identifying paths out of reports.

Run the tests with `python -m unittest discover -s tests -v`. They use synthetic inputs and work offline.

The code is available under the [MIT license](LICENSE).
