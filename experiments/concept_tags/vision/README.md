# Does a pen tag tell us the robot picked up the pen?

In one real SO-101 wrist-camera recording the red pen lies across the table by the open fingers. In another, it stands between the fingers. The recorder marked the first attempt a failure and the second a success. At the low image budget UCE-Gemma returned **the same four on/off tags** for episodes 58 and 59. Two concern red. The others concern pens and specialized tools.

For a builder, a useful search tag can be a poor way to score a pickup. Keep the original images and a simple pixel comparison when evaluating a tag-based review tool.

## Fresh CPU comparison

We re-decoded [TakuyaHiraoka's real wrist videos](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85), using 44 autonomous pen attempts as examples and 44 later ones as tests. Each method compared an image with the average success and average failure in the examples. We held out complete files. The outcomes below measure agreement with the recorded rewards. No new physical trials, simulation, policy training, or command generation took place.

| Representation | Correct on last image, of 44 | Failed attempts called successful, of 23 | Successful attempts called failures, of 21 | Correct on opening image, of 44 |
|---|---:|---:|---:|---:|
| RGB shrunk to 24×24 | 42 | 0 | 2 | 18 |
| Google EmbeddingGemma 2 | 41 | 0 | 3 | 23 |
| UCE-Gemma top 128 scores | 37 | 3 | 4 | 25 |
| UCE-Gemma default on/off tags | 30 | 10 | 4 | 28 |

The binary method already got 28 of 44 right from the opening view, only two fewer than from the last image. The opening picture can reveal starting difficulty or scene differences. With so few trials this could also be noise. We cannot say these tags tracked the grasp.

This revisits a [known easy setting for pixels](https://github.com/H-Brian/nightbench/tree/4225bf1358864654d0faaec01ade7996a29f1522/experiments/review_timing) and isolates what can disappear as pictures are reduced to named tags. All 44 new last-image pixel predictions matched our saved ones. The one-example gap between pixels and the dense model carries little weight. We studied one task and camera, and files may share the same setup or recording session. Images may reveal shortcuts such as the arm pose. We did not verify each reward by eye. This says little about unfamiliar scenes, contact dynamics, or what the robot should do next.

## What was lost?

**Exploratory tag check.** After inspecting three reference examples, we tracked the pen tag (42289). It appeared on the final images of 18 of 21 successful attempts and 11 of 23 failed ones. Adding 10520, another writing-instrument tag, left the counts unchanged. Neither appeared on the eight toy-task last images. Those earlier clips are a small comparison. The task label says which object was requested and does not guarantee what is visible.

**After-the-fact check on identical codes.** The 44 final images yielded 26 distinct sets of active IDs. Two sets covered both outcomes. Nine attempts shared one code, with six successes and three failures. Three shared the other, with one success and two failures. Even a rule with access to the answers that picks the majority outcome for each code must miss at least **4 of 44**. This applies only to deterministic decisions based solely on the unordered active IDs in this sample. Our specific comparison missed 14. The pixel rule got all 12 of those cases right. We chose these cases after finding tag conflicts, so this is a diagnostic example, not a new test set.

**Image budget mattered.** We re-encoded only those 12 images at Google’s default budget of 280 image tokens. They produced nine distinct tag sets. Episodes 58 and 59 now had different tags. Episodes 80 and 97 still shared a set across opposite outcomes. The minimum possible misses on these selected examples fell from four to one. A different tag does not guarantee a correct decision. We did not measure full-budget accuracy across all 44 test attempts.

## Scope

The visual comparison uses Google's small 70-token image setting and UCE's default binary threshold. The [UCE authors](https://huggingface.co/klpeng/uce-gemma/blob/250b1e7efac4fc1ff47532fa998bb753738daa73/README.md) report fidelity on text. We supplied visual vectors from their named Google backbone separately. Related approaches include [LeRobot's image reward classifier](https://huggingface.co/docs/lerobot/hilserl) and [RoboJev](https://huggingface.co/collections/josefchen/robojev-robot-task-success). We did not run those methods. The question here is what the extra step from dense image vectors to on/off concept tags preserves.

See the [local plan](VISION_PLAN.md), [repeat instructions](REPRODUCE.md), [per-attempt comparison](image_results.json), and [targeted image-budget check](sensitivity.json).
