# Nightbench by [Rumi Robotics](https://rumirobotics.com/)

**[Run the free dataset diagnostic](https://rumirobotics.com/diagnose/)** · Paste a public Hugging Face LeRobot URL to check motion tables, camera declarations, split overlap and command coverage. [Scope and limits](web/diagnose/README.md)

**Can ACT train faster on fewer images?** Using every fourth starting image saved time over four full passes. One full pass was faster still. [Compare compute budgets and check command coverage](experiments/act_budget/)

**How much of a grasp can we leave out?** Keeping one in four evenly spaced samples preserved most performance in a simulated pickup and a separate wrist-camera prediction test. [Compare the two tests](experiments/compress_pick/)

**Can two frames teach a push?** In a fresh simulation test, training with two random marker images per demonstration produced 172 successful pushes in 384 trials. All 40 images produced 137 successes and endpoints alone produced 57. [See the training experiment](experiments/demo_budget/)

**Which moments should a robot reviewer keep?** At eight samples per second, evenly spaced views captured the settling time more reliably than the biggest movements in two simulations. [Compare four sampling rules](experiments/frame_budget/) · [Timing baseline](experiments/event_timing/)

**Is the cube still falling?** A position check fired before floor proximity on 83 of 86 triggered MuJoCo drops. [Compare two scoring rules in two engines](experiments/bin_checks/) · [Research priorities](RESEARCH.md)

An open-source toolkit for inspecting robot training data, testing AI models and evaluating robot learning.

**Can a robot tell when it’s done?** A model accepted 24 of 172 near misses in a 2D drop test. In a separate scripted test, a model using horizontal position alone gave identical scores to a cube held over the target and one resting on it. [Study and code](experiments/success_judge/)

**Check a robot recording before you train on it.** Nightbench Inspect reviews local LeRobot datasets for missing pictures, questionable camera labels and sensor statistics that disagree with the readings. It runs on a CPU and leaves your files untouched.

[Try the interactive example](https://rumirobotics.com/inspect/) · [Browser tools](https://huggingface.co/spaces/H-Brian/nightbench) · [New to robot training?](https://rumirobotics.com/primer/)

**Did the robot pick up the pen?** A classifier using AI tags counted 10 of 23 failed pickups as successes. A tiny color image caught all 23 failures and missed two successful pickups. [Compare the 44 recorded attempts](experiments/concept_tags/) and [see what the tags missed](https://rumirobotics.com/concepts/).

**When should a robot learn from a correction?** A simulated arm kept hold of a cube in 406 of 512 trials after learning from late software takeovers, compared with 364 when we excluded those commands. An earlier switch gave a much smaller, uncertain difference. The arm knew the cube’s position. [Compare the trials](https://rumirobotics.com/pickup-handoffs/) or [run the simulation](experiments/pickup_handoffs/).

**Can your training code read the wrist camera?** A public video opened at the start, yet two readers failed on the same 2,498 requests across four demonstrations. Both read the next 911. [Check specific commands locally](INSPECT.md#check-the-pictures-for-specific-commands) or [see the evidence and the correction to our overlap rule](experiments/camera_reads/).

**When is a robot task finished?** A gripper can open after a robot stops trying. Counting those later frames changed the release signal in 6 of 50 marker attempts and none of 50 nut placements. [Compare the stopping points](experiments/review_endpoints/) or [try the interactive example](https://rumirobotics.com/data-verification/#review-endpoints).

**Did the robot fail, or did someone reset the table?** In 67 recorded bowl placements, the last picture flagged 10 successful attempts. Checking both ends of the final four seconds cut that to three. Both checks caught all 23 failures. [See why a later drop could fool this check](experiments/review_timing/).

## Run Nightbench Inspect

Use Python 3.10 or newer and Git. The demo creates a temporary example with known problems. Replace `./my-dataset` with the local LeRobot v3 folder that contains `meta/info.json`.

```sh
python -m pip install 'nightbench-split-check[video] @ git+https://github.com/H-Brian/nightbench.git@main'
nightbench inspect --demo
nightbench inspect ./my-dataset --video
```

| If the report flags… | Why it matters | What to do |
|---|---|---|
| A short video or repeated picture | A training example could pair a command with the wrong scene. A pause can also repeat a picture. | Inspect the whole affected recording and the recorder log. |
| A constant channel with a positive saved spread | Scaling a tiny sensor change by a tiny number can make it look large to the model. | Compare the saved statistics with the readings before changing the model. |
| A possible camera reversal | A model expecting a view from the wrist may receive a stationary view instead. | Play both clips and compare them with the model’s camera names. |

**Read the coverage lines.** By default, `--video` samples up to three episodes. A skipped check tells you nothing about that input. A clear report cannot establish that every picture matches its command. [Full guide, limits and automation](INSPECT.md)

**Edited or merged recordings?** See the [video merge diagnostic study](experiments/merge_intervals/). Read-only prototype reports which recorded command indices have missing or conflicting camera times. Keep source recordings, compare returned images against the inputs, and try keeping video files separate when joining mixed clocks.

## Which tool should I use?

| Job | Command |
|---|---|
| [Review recordings and match model camera names](INSPECT.md) | `nightbench inspect ./data-folder --video --model ./checkpoint` |
| [Locate camera read failures in selected episodes](INSPECT.md#check-the-pictures-for-specific-commands) | `nightbench inspect ./data-folder --verify-reads 7 8 --read-cameras wrist` (requires LeRobot) |
| [Check for shared video or matching movement at clip edges](TOOLS.md#check-a-split) | `nightbench check ./data-folder --method both --split split.json` |
| [Compare whole movements and labels across collections](MIX.md) | `nightbench mix ./first ./second --format text` |
| [Explore a hypothetical input change](experiments/input_stress/) | `nightbench stress --help` |

[All tools and examples](TOOLS.md) · [Training guide](TRAINING.md)

## Research and Field Notes

**Research — [Robot agent verification](experiments/robot_agent_verification/).** In published simulated robot-agent logs, 1,217 of 1,578 episodes with positive status on every command still failed the task. We are testing ways to judge the evidence of an outcome, not building a generic safety gate. [Explore the evidence and limitations](experiments/robot_agent_verification/).

**Who gave the commands?** In 49 successful SO-101 pickups, 495 training examples started under software control and included human corrections later. Ignoring those corrections lowered command prediction error by only 0.03% in a matched output-layer test. We didn’t measure pickup success on this pen task. [Check your own recordings](experiments/training_targets/) or [explore a handoff](https://rumirobotics.com/data-verification/#training-targets).

[Rumi Robotics](https://rumirobotics.com/) is an independent lab for builders of affordable robots. We run software checks, replay published models on recordings and test ideas in simulation. We haven’t run our own physical arm trials.

- [Does a small local model need to be tuned?](experiments/model_specializer/) In an exploratory simulated skill-selection study, a conventional text classifier beat several adaptations of SmolLM2-135M; it still failed all indirect instructions. The same physics controller carried out each choice. Not arm or camera-policy performance.
- [Can a merged recording return the wrong pictures?](experiments/merge_intervals/) In a deliberately mixed-clock merge of 2,668 recorded commands, 2,426 raised read errors and one returned both earlier pictures. Keeping files separate preserved every command and both views. Two proposed fixes also passed forward joins.
- [Can three tools spot a missing picture?](experiments/inspect_comparison/) One missing picture shifted 34 of 40 training pairs in a controlled test. A second example shows why automatic deletion could discard good data.
- [Did the model do worse?](experiments/camera_slots/LAG.md) We moved one camera ahead by a frame in ten recorded examples. Arm prediction error rose five times and fell five times.
- [Why we paused the standalone leakage detector](STUDIES.md#we-found-little-overlap-in-a-filtered-sample-of-robot-recordings). We found little overlap in a filtered sample. Most search results were excluded.

[Study summaries](STUDIES.md) · [Research agenda](RESEARCH.md) · [Field Notes](FIELD_NOTES.md) · [Experiments](experiments/) · [Reproduce the results](REPRODUCING.md)

## Did a check change your decision?

[Share an Inspect field report](https://github.com/H-Brian/nightbench/issues/new?template=inspect.md). A false alarm or a missed problem is useful too. You can report a recording check on its own or include existing simulator or physical trial counts separately.

Contact Rumi Robotics at [hbriandev@proton.me](mailto:hbriandev@proton.me) or [share one public example](https://github.com/H-Brian/nightbench/issues/new). Include what you expected, what happened, the exact dataset or model revision and the decision it affects. Omit private recordings, credentials and personal file paths.

[Contributing](TOOLS.md#contributing) · [MIT license](LICENSE)
