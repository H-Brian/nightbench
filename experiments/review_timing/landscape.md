# Does the video show what was requested?

Related work · 22 December 2026

**Keep the review step.** A builder could ask Inspect to show the instruction, a few useful frames, and why the clip deserves a second look. An arm can follow the wrong bowl even when the instruction is correctly recorded. Let the reviewer distinguish a failed attempt, a mismatched label, and an inconclusive view. Leave the dataset untouched.

## What already exists

- **The closest comparison comes from the dataset publisher.** [Shisso Robotics](https://shissorobotics.com/blog/2026/10/16/judging-a-rollout-the-zero-false-positive-rule/) already [tracked the two bowls by color, coverage, and position](https://github.com/ravediamond/paper-vs-hardware/blob/3d2f7b00d5461683867a40ebe6548ddeb048b570/posts/2026-10-23-paper-vs-hardware-robometer/scripts/g9c_judge.py). On 88 attempts, the last frame gave 86.4% accuracy. Waiting for motion to stop or a timeout gave 94.3%. All 12 last-frame mistakes came after the operator reset the scene. These results cover a different set from the 69 public attempts below.
- **Models already score these recordings.** Shisso [compared video judges](https://shissorobotics.com/blog/2026/11/15/paper-vs-hardware-failbench/) following [FailBench](https://arxiv.org/abs/2609.03611). On [69 bowls attempts alone](https://github.com/ravediamond/paper-vs-hardware/blob/3d2f7b00d5461683867a40ebe6548ddeb048b570/posts/2026-11-15-paper-vs-hardware-failbench/expected/RESULT.md), balanced accuracy averaged the success and failure detection rates. RoboReward-8B scored 95.5%, elapsed time 58.5%, and Qwen3-VL-8B 52.3%.
- **Adjacent research and products cover much of the workflow.** [MMPF](https://arxiv.org/abs/2608.07895) studies instruction mismatches. [LeRobot](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/docs/source/robometer.mdx) and the [RoboJev plugin](https://github.com/josefchen/robojev/blob/79a5e2ff59e013e726d66166495be3e59ecf4235/lerobot_plugin/README.md) offer learned scoring. [Qualia](https://qualia.dev/) advertises episode outcomes and failure timing. These are documented offerings. We did not test those integrations.
- **There is a concrete review need.** [LeRobot issue 4321](https://github.com/huggingface/lerobot/issues/4321) requested showing instructions alongside recordings to check object and task mismatches. [PR 4322](https://github.com/huggingface/lerobot/pull/4322) supplied that feature. Demand for a separate product remains unproven.

## Recount of the publisher's saved model outputs

All 69 IDs, lengths, and outcomes matched the [pinned release](https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts/blob/e74822a9cb6d727fc4d58897809a2e0e5b3c3238/README.md). We excluded two pickup-only cases. The table counts matches to the published outcome on the 67 placement attempts. No models were run here. Camera inputs, prompts, and frame selection can differ between methods.

| Saved whole-view prediction | Successes identified | Failures identified |
|---|---:|---:|
| RoboReward-8B | 40/44 | 23/23 |
| Qwen3-VL-8B | 2/44 | 23/23 |
| Qwen3-VL-4B | 0/44 | 23/23 |

One follow-up question is whether a small local check saves review time while surfacing cases the other judge missed. Look at the four successful attempts RoboReward flagged as failures (39, 57, 59, 61). Episode 57 was barely below zero. Count every undecided clip and compare a final-frame check with and without known reset times. Show results excluding 29 and 30 because the publisher already corrected those labels with help from a similar camera check. One scene with one placement instruction cannot establish that a model understands language.

<details>
<summary>Repeat the recount with Python 3 and a public connection</summary>

```python
import csv
from urllib.request import urlopen

def records(url):
    with urlopen(url, timeout=60) as response:
        return list(csv.DictReader(response.read().decode().splitlines()))

labels = records("https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts/"
                 "resolve/e74822a9cb6d727fc4d58897809a2e0e5b3c3238/meta/rollout_labels.csv")
root = ("https://raw.githubusercontent.com/ravediamond/paper-vs-hardware/"
        "3d2f7b00d5461683867a40ebe6548ddeb048b570/posts/"
        "2026-11-15-paper-vs-hardware-failbench/data/")
for model in ("rr8b", "q8b", "q4b"):
    raw = records(f"{root}{model}/{model}_scores.csv")
    scores = [x for x in raw if x["mode"] == "whole" and x["source"] == "rollouts"]
    assert len(labels) == len(scores) == 69
    selected = []
    for i, (s, lab) in enumerate(zip(scores, labels)):
        assert s["ep"] == f"rollouts/{i}" and int(lab["episode_index"]) == i
        assert lab["length"] == s["length"]
        actual = lab["outcome"] == "success"
        assert int(s["label"]) == actual
        if lab["policy"] != "turbovla_a":
            selected.append((i, actual, float(s["score"]) > 0))
    assert len(selected) == 67 and sum(t for _, t, _ in selected) == 44
    print(model, sum(t and y for _, t, y in selected), "of 44 successes,",
          sum(not t and not y for _, t, y in selected), "of 23 failures")
    if model == "rr8b":
        print("Missed successes", [i for i, t, y in selected if t and not y])
```

</details>
