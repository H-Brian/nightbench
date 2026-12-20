# Nightbench

**Check a robot recording before you train on it.** Nightbench reviews local LeRobot datasets for missing pictures, questionable camera labels and sensor statistics that disagree with the readings. It runs on a CPU and leaves your files untouched.

[Try the interactive example](https://rumirobotics.com/preflight/) · [Browser tools](https://huggingface.co/spaces/H-Brian/nightbench) · [New to robot training?](https://rumirobotics.com/primer/)

## Run Preflight

Use Python 3.10 or newer and Git. The demo creates a temporary example with known problems. Replace `./my-dataset` with the local LeRobot v3 folder that contains `meta/info.json`.

```sh
python -m pip install 'nightbench-split-check[video] @ git+https://github.com/H-Brian/nightbench.git@main'
nightbench preflight --demo
nightbench preflight ./my-dataset --video
```

| If the report flags… | Why it matters | What to do |
|---|---|---|
| A short video or repeated picture | A training example could pair a command with the wrong scene. A pause can also repeat a picture. | Inspect the whole affected recording and the recorder log. |
| A constant channel with a positive saved spread | Scaling a tiny sensor change by a tiny number can make it look large to the model. | Compare the saved statistics with the readings before changing the model. |
| A possible camera reversal | A model expecting a view from the wrist may receive a stationary view instead. | Play both clips and compare them with the model’s camera names. |

**Read the coverage lines.** By default, `--video` samples up to three episodes. A skipped check tells you nothing about that input. A clear report cannot establish that every picture matches its command. [Full guide, limits and automation](PREFLIGHT.md)

## Which tool should I use?

| Job | Command |
|---|---|
| [Review recordings and match model camera names](PREFLIGHT.md) | `nightbench preflight ./data-folder --video --model ./checkpoint` |
| [Check for shared video or matching movement at clip edges](TOOLS.md#check-a-split) | `nightbench check ./data-folder --method both --split split.json` |
| [Compare whole movements and labels across collections](MIX.md) | `nightbench mix ./first ./second --format text` |
| [Explore a hypothetical input change](experiments/input_stress/) | `nightbench stress --help` |

[All tools and examples](TOOLS.md) · [Training guide](TRAINING.md)

## Research and Field Notes

Nightbench is the open-source toolkit of [Rumi Robotics](https://rumirobotics.com/), an independent lab for builders of affordable robots. We run software checks, replay published models on recordings and test ideas in simulation. We haven’t run our own physical arm trials.

- [Can three tools spot a missing picture?](experiments/preflight_comparison/) One missing picture shifted 34 of 40 training pairs in a controlled test. A second example shows why automatic deletion could discard good data.
- [Did the model do worse?](experiments/camera_slots/LAG.md) We moved one camera ahead by a frame in ten recorded examples. Arm prediction error rose five times and fell five times.
- [Why we paused the standalone leakage detector](STUDIES.md#we-found-little-overlap-in-a-filtered-sample-of-robot-recordings). We found little overlap in a filtered sample. Most search results were excluded.

[Study summaries](STUDIES.md) · [Research agenda](RESEARCH.md) · [Field Notes](FIELD_NOTES.md) · [Experiments](experiments/) · [Reproduce the results](REPRODUCING.md)

## Did a check change your decision?

[Share a Preflight field report](https://github.com/H-Brian/nightbench/issues/new?template=preflight.md). A false alarm or a missed problem is useful too. You can report a recording check on its own or include existing simulator or physical trial counts separately.

Contact Rumi Robotics at [hbriandev@proton.me](mailto:hbriandev@proton.me) or [share one public example](https://github.com/H-Brian/nightbench/issues/new). Include what you expected, what happened, the exact dataset or model revision and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
