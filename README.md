# Nightbench by [Rumi Robotics](https://rumirobotics.com/)

[![Tests](https://github.com/H-Brian/nightbench/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/H-Brian/nightbench/actions/workflows/test.yml) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) [![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Nightbench is the first product from Rumi Robotics, an independent applied research lab. We combine robotics research, computer science, and mathematics to expand what robots can learn, where they can work, and what they can do for people.

Nightbench helps you check demonstrations before training. Use it to find missing camera images, repeated recordings, and unexpected sensor statistics in LeRobot datasets.

| Where are your recordings? | Start here |
|---|---|
| Public on Hugging Face | [Run the free browser diagnostic](https://rumirobotics.com/diagnose/). Paste a dataset URL or open the saved PushT example. No sign-in required. |
| On your computer | [Use Nightbench Inspect](INSPECT.md). Check local files and request specific camera images without changing your recordings. |

[![Saved PushT report showing 206 episodes, 25,650 frames, five checks, and one unverified item](docs/pusht.svg)](https://rumirobotics.com/diagnose/)

The browser checks motion data and camera declarations. Use Inspect to test video reads. A clean report cannot establish that a demonstration succeeded or that every image matches its command. [Browser limits](web/diagnose/README.md) · [Other tools](TOOLS.md)

**What should you teach next?** [Compare six practice plans](https://rumirobotics.com/primer/#budget-lab) using the lab’s camera simulation. The [experimental planner](experiments/so101-next/) suggests pickup positions. Check its suggestions against an evenly spaced baseline.

**Choosing a controller?** [Change the mix of two SO-101 jobs](https://rumirobotics.com/primer/#workload-lab) in Rumi’s interactive lesson. See how the preferred model changes with the job and the time spent waiting. The [study](https://github.com/H-Brian/rumi-research/tree/main/studies/so101-workload/) uses published trial scores and illustrative timing.

## Try Nightbench in 60 seconds

[Open the saved PushT report](https://rumirobotics.com/diagnose/?example=pusht), read the evidence and suggested next check, then run the diagnostic on your own public dataset. Copy a pinned link to reproduce the check; a large export may return a bounded, explicitly partial motion sample.

## Independent reproduction

On December 21, contributor **gangj277** independently reproduced Nightbench’s dropped-frame case through LeRobotDataset and PyTorch DataLoader. A window for the first synthetic episode received the next episode’s first image without padding. [Independent reproduction on LeRobot PR #4989](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929) · [Our follow-up and limitations](FIELD_NOTES.md). This supports the specific synthetic failure mode; it does not establish prevalence or an upstream fix.

We also opened a [public dataset discussion](https://huggingface.co/datasets/arash2060/so101-generalist-pretrain-v1/discussions/2) about recording checks. It is an outreach thread, not independent validation.

## Research at Rumi Robotics

**[Why keep the original stop time?](RESEARCH.md#january-2--keep-the-original-stop-time)** When we timed shorter clips, 151 successful placements looked 21.4% faster. Keep the full timeline alongside each review decision. [Try both clocks](https://rumirobotics.com/research/robot-progress/#compare).

**[Can a gripper make better use of a second try?](https://rumirobotics.com/research/adaptive-grasp/)** On 512 simulated pickups per engine, Rumi’s experimental controller completed three extra jobs in Jolt and seven in Godot Physics over each engine’s best baseline. Both gains fell short of the target. [Inspect the outcomes and scoring code](https://github.com/H-Brian/rumi-research/tree/main/studies/adaptive-grasp).

**[Can a camera tell when a part will fit?](evidence/camera-clearance/README.md)** In a simulated 320 × 180 view tilted up half a degree, two reference marks prevented 44 jams at the cost of skipping six useful pushes. [Try the camera and replay both engines](https://rumirobotics.com/research/briefs/camera-clearance/).

**[Can a closed lid fool a robot?](https://rumirobotics.com/coffee-lid/)** In 11 simulated layouts, the points used to check a closed lid were identical with and without a coffee pod. Save a view of the pod before the lid hides it. [Rumi Research code and results](https://github.com/H-Brian/rumi-research/tree/b1c3733edce4816aba58ffe8854e4bb39cec0e8b/studies/coffee-lid)

**[Does a camera frame arrive too late?](https://rumirobotics.com/clock-check/)** Rumi Research tested the effect of old observations on a moving target. The [small CPU example](https://github.com/H-Brian/rumi-research/tree/main/studies/observation-age) is a simulation. Nightbench checks the underlying recordings. It cannot verify an object’s release from a command timestamp alone.

**New research · December 27:** [Can AI reject absent robot events?](evidence/gam/README.md) GAM triggered on all 22 absent-event queries in four simulator-footage settings. RGB triggered on two. This is a small research-only test, not a Nightbench feature.

**[Two gripper markers (NB-016)](evidence/two-gripper-markers/README.md)** recovered the four simulated falls missed in [NB-015](evidence/gripper-drop/README.md). In fresh trials with one marker briefly hidden and a small distractor, a backup raised detections from 0/32 to 32/32 per physics backend. With two similar objects all 64 outcomes were unknown. This research is separate from the diagnostic.

## Try a recording failure

Use Python 3.10+ in a virtual environment. The example creates temporary local data. It does not download a robot dataset.

```sh
python -m pip install 'nightbench @ https://github.com/H-Brian/nightbench/archive/refs/heads/main.zip'
nightbench inspect --demo --case short-video
```

The first episode has 40 commands and a video span of just 39 frames. Inspect flags the boundary and explains why the train/test split is uncertain. Try `--case baseline` for comparison or omit `--case` to see all three problems together.

## Run on your recordings

Use the local LeRobot v3 folder containing `meta/info.json`. This command saves the report and returns a nonzero status if timing or duplicate detection cannot clear.

```sh
nightbench inspect ./my-dataset --format json --require timing duplicates > review.json
```

[All four examples and exit codes](CHECK.md) · [GitHub Actions template](examples/nightbench.yml) · [Install video support](INSPECT.md) · [Changes](CHANGELOG.md)

<details>
<summary>See the first ten lines of the combined Inspect demo</summary>

```text
Nightbench Inspect  |  2 episodes  ·  80 rows  ·  Synthetic demo
REVIEW    Video duration  ·  Short video spans in 1 of 2 episodes. A command could get the wrong picture. Inspect the whole recording.
          Episode 0 · observation.images.front · 39 frames for 40 rows (neighbor_at_risk)
REVIEW    Constant channels  ·  Positive saved standard deviation on 1 of 1 constant channels. Check how the statistics were computed.
          observation.state[1] · saved spread 1e-06
SKIPPED   Wrist camera  ·  Add --video to inspect sampled pictures.
SKIPPED   Repeated pictures  ·  Add --video to inspect sampled pictures.
REVIEW    Repeated movements  ·  1 of 2 episodes repeat an entire movement. Check labels and sampling weights before removing anything.
          Example episode IDs · [[0, 1]]
CLEAR     Shared video intervals  ·  No shared intervals in the same camera file.
```

</details>

[Documentation index](docs/README.md)

## Three checks worth running

- **Read images throughout each recording.** Two readers opened a wrist video but failed on the same [2,498 requests across four demonstrations](experiments/camera_reads/).
- **Check alignment after a dropped frame.** One forced drop shifted [nine of 40 command and image pairs](experiments/video_boundary/) in a controlled test.
- **Compare saved statistics with actual readings.** [15 of 51 constant channels](FIELD_NOTES.md#a-still-sensor-appeared-to-vary) had a positive saved standard deviation in three public datasets.

## Current priorities

Nightbench currently ships [browser dataset diagnostics](https://rumirobotics.com/diagnose/) and local [Inspect](INSPECT.md). The lab is investigating additional capabilities; these are not supported automated products:

| Capability | Status |
|---|---|
| Recording integrity and motion checks | Available within documented limits |
| Demonstration selection and training efficiency | Research-only experiments |
| Failure diagnosis, adaptive test selection, and policy regression testing | Proposed research; no general automated diagnosis or scoring feature |

Make reports easier to act on, verify findings on published recordings, and reproduce problems with upstream maintainers. [Toolkit roadmap](RESEARCH.md) · [Field Notes](FIELD_NOTES.md)

**[Explore the cross-simulator evidence matrix](https://rumirobotics.com/research/cross-simulator/#matrix)** · Five simulated arms disagreed on 67 of 128 placements. [Inspect each trial](https://rumirobotics.com/research/cross-simulator/#compare) or [run the analysis](https://github.com/H-Brian/rumi-research/tree/main/studies/arm-transfer). This separate study tests how a robot task is scored.

Rumi Robotics publishes its [research agenda and emerging technology experiments](https://github.com/H-Brian/rumi-research) separately. Recent research: [Completion, release, and stability audit](https://github.com/H-Brian/rumi-research/tree/809bc8b5d75a43cfa059f644bb23d70e80d2a0ff/studies/completion-audit) (December 25; simulation and virtual recordings; review-only), and [A recording-length baseline and causal replay of an endpoint judge on ArmnetBench](https://github.com/H-Brian/rumi-research/tree/main/studies/robot-judge-audit). These are exploratory evaluation studies, not diagnostic features. [Earlier studies](STUDIES.md) · [Experiment archive](experiments/) · [Reproduction guide](REPRODUCING.md)

## Did a check change your decision?

[Share an Inspect field report](https://github.com/H-Brian/nightbench/issues/new?template=inspect.md). A false alarm or a missed problem is useful too. You can report a recording check on its own or include existing simulator or physical trial counts separately.

Contact Rumi Robotics at [hbrian@rumirobotics.com](mailto:hbrian@rumirobotics.com) or [share one public example](https://github.com/H-Brian/nightbench/issues/new). Include what you expected, what happened, the exact dataset or model revision, and the decision it affects. Omit private recordings, credentials, and personal file paths.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [MIT license](LICENSE)
