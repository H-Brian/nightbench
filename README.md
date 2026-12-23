# Nightbench by [Rumi Robotics](https://rumirobotics.com/)

Check robot demonstrations before training. Nightbench helps you find missing camera images, repeated recordings and unexpected sensor statistics in LeRobot datasets.

| Where are your recordings? | Start here |
|---|---|
| Public on Hugging Face | [Run the free browser diagnostic](https://rumirobotics.com/diagnose/). Paste a dataset URL or open the saved PushT example. No sign-in required. |
| On your computer | [Use Nightbench Inspect](INSPECT.md). Check local files and request specific camera images without changing your recordings. |

The browser checks motion data and camera declarations. Use Inspect to test video reads. A clean report cannot establish that a demonstration succeeded or that every image matches its command. [Browser limits](web/diagnose/README.md) · [Other tools](TOOLS.md)

## Run Nightbench Inspect

Use Python 3.10 or newer and Git. The demo creates a temporary example with known problems. Replace `./my-dataset` with the local LeRobot v3 folder that contains `meta/info.json`.

```sh
python -m pip install 'nightbench-split-check[video] @ git+https://github.com/H-Brian/nightbench.git@main'
nightbench inspect --demo
nightbench inspect ./my-dataset --video
```

## Three checks worth running

- **Read images throughout each recording.** Two readers opened a wrist video but failed on the same [2,498 requests across four demonstrations](experiments/camera_reads/).
- **Check alignment after a dropped frame.** One forced drop shifted [nine of 40 command and image pairs](experiments/video_boundary/) in a controlled test.
- **Compare saved statistics with actual readings.** [15 of 51 constant channels](FIELD_NOTES.md#a-still-sensor-appeared-to-vary) had a positive saved standard deviation in three public datasets.

## Current priorities

Make reports easier to act on, verify findings on published recordings and reproduce problems with upstream maintainers. [Toolkit roadmap](RESEARCH.md) · [Field Notes](FIELD_NOTES.md)

Rumi Robotics publishes its [research agenda and emerging technology experiments](https://github.com/H-Brian/rumi-research) separately. [Earlier studies](STUDIES.md) · [Experiment archive](experiments/) · [Reproduction guide](REPRODUCING.md)

## Did a check change your decision?

[Share an Inspect field report](https://github.com/H-Brian/nightbench/issues/new?template=inspect.md). A false alarm or a missed problem is useful too. You can report a recording check on its own or include existing simulator or physical trial counts separately.

Contact Rumi Robotics at [hbriandev@proton.me](mailto:hbriandev@proton.me) or [share one public example](https://github.com/H-Brian/nightbench/issues/new). Include what you expected, what happened, the exact dataset or model revision and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
