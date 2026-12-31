# Which recordings deserve a second look?

[Nightbench](../../README.md) · Rumi Robotics · 22 December 2026

**The best lead was when to look.** In 67 real SO-101 bowl placements, examining the last picture alone sent 10 successful attempts for unnecessary review. Looking across the last four seconds reduced that to three. Both versions flagged all 23 recorded failures. The window comparison was a follow-up using the same recordings. We have no evidence yet that it will work with another camera or task.

**Keep the timing experiment. Hold the automatic Inspect warning.** Requiring a small model to agree with the bowl rule concealed both historical label errors. On multiple recordings from other sources, requiring agreement did not consistently beat each method alone for the same number of human reviews. A failed attempt can have a perfectly correct instruction. Don't change a label or discard a clip based on these scores.

**Try it.** [Compare frame choices in the Space](https://h-brian-nightbench.static.hf.space/data-verification.html#review-timing) or run `python window_check.py` in this directory to recount the [saved scores](results/timing.json) using only Python. [Read the reproduction guide](REPRODUCE.md) to rerun the video checks without downloading any neural models.

**Why this happens.** A robot puts a blue bowl inside a pink one. A person separates them for the next attempt while the camera is still running. The last picture looks like a failure. A robot that briefly succeeds and then drops the bowl could leave similar evidence. Watch the transition before acting on the label. [Shisso Robotics](https://shissorobotics.com/blog/2026/10/16/judging-a-rollout-the-zero-false-positive-rule/) previously documented the reset problem and studied a different rule on its own data.

| What the check uses | Successful attempts sent for review | Failed attempts flagged |
|---|---:|---:|
| Last picture | 10 of 44 | 23 of 23 |
| Both ends of the last four seconds | 3 of 44 | 23 of 23 |
| Any of 21 samples in that window | 3 of 44 | 23 of 23 |
| Three consecutive positive samples | 3 of 44 | 23 of 23 |

All four methods also use the opening picture to locate both bowls. The two-endpoint rule counts a positive at **either** end. We tried it after seeing the other results. It matched the two denser checks on every clip. We have not benchmarked decoding time. All seven recovered successes had a known reset, and no failed attempt ever looked successful in the 21 samples. This collection therefore cannot demonstrate how a rule handles a later drop. Total flags fell from 33 to 26. The number of reviews saved on other tasks is unknown.

## What the study measured

We ran three small image models locally on CPU. They turn pictures into numbers. To predict the outcome we compared each picture with the average for known successes and the average for failures on the same task. Only TinyCLIP can compare pictures with text here. These models did not pilot a robot or learn new weights. We also tried simple checks using pixels, color, position, and recording length.

The main comparison used **319 scored SO-101 attempts** from three public sources. We also checked direction in 30 physical Koch-arm videos. These are new computations on other people's real-world recordings. Rumi Robotics did no hardware trials or simulation in this study. Known outcomes came from the sources. We measured agreement, not the effect of changing training data on later robot behavior.

### 1. The only two verified historical errors in this test

[Shisso Robotics](https://shissorobotics.com/blog/2026/10/16/judging-a-rollout-the-zero-false-positive-rule/) already studied resets and used its own deterministic judge. The [publisher](https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts/blob/e74822a9cb6d727fc4d58897809a2e0e5b3c3238/README.md) identified two reversed placements and confirmed them by eye. We independently compared the [first release](https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts/tree/34884db788e058cf3ef6430c948b071ac2b5d305) with [the correction](https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts/tree/bad1c8ea363789f5f55f9098e775f7361a0f019f) and the pinned later release. The video file digests for all seven front-camera files match across the three releases. Only episodes 29 and 30 changed outcome. We verified the outcome change and did not independently adjudicate each picture by eye.

We replayed the original 46 success labels for the placement task. To avoid using the correction when building reference examples, we restored both prior success labels in the reference pool. Each example was scored using other controller families, or with no reference images for the text and color checks. This comparison uses the last picture before a marked reset when available. The color rule is our own simple approximation. We knew about the reversal cases and inspected episode 0 for palette choices. This was a retrospective check.

| Method | Positions of 29 and 30, most suspicious first | Corrections in first five | Other clips in first five |
|---|---|---:|---:|
| Color and placement | 3, 4 | 2 | 3 |
| TinyCLIP with text only as reference | 1, 3 | 2 | 3 |
| TinyCLIP with labeled photos | 2, 5 | 2 | 3 |
| DINOv2 Small with labeled photos | 19, 35 | 0 | 5 |
| Pixels with labeled photos | 4, 31 | 1 | 4 |

A **ranking** orders the review queue. A **threshold** decides which recordings get an alert. The five-clip budget was exploratory. At the fixed decision threshold, the color rule flagged 29, 30, and four genuine successes. Requiring DINOv2 to agree flagged only episode 61, a genuine success. Both errors became disagreements. Sending disagreements for review would be a different workload. TinyCLIP with labeled photos ranked both highly but at its fixed threshold flagged neither. No new label errors are claimed.

### 2. A better time to look

The color rule requires a visible blue bowl, a substantially hidden pink bowl, enough blue movement, and a finish close to the original pink bowl position. One mistake it can make is to assume that the destination stays put. A moved stack or occlusion can confuse it.

| Frame selection | Successes flagged out of 44 | Failures found out of 23 | Correct out of 67 |
|---|---:|---:|---:|
| Last recorded frame | 10 | 23 | 57 |
| One second before the last frame | 8 | 23 | 59 |
| Any positive view in final 4 seconds | 3 | 23 | 64 |
| Three consecutive positives in that window | 3 | 23 | 64 |
| Last frame before a marked reset, else last frame | 4 | 23 | 63 |
| One second before that selected frame | 1 | 23 | 66 |

The first four choices use no reset information to decide. We sampled 21 views at 0.2 second intervals including both ends. Three consecutive positives span 0.4 seconds. Requiring persistence added no benefit here. All ten raw last-frame false alarms occurred among the 11 recordings with marked resets. The window still flagged successful attempts 7, 23, and 57. A temporary placement followed by a fall could fool a short window. An unmarked reset is possible.

The final two rows use annotations that a new builder may lack. The control one second earlier was planned before running the local image models. The raw four-second check followed the observation that all four annotated-end errors were on marked clips. All six rules caught the two historical reversals. Excluding both corrected episodes leaves the annotated-end color result at 21 of 21 failures caught and 4 of 44 successes flagged. Removing episode 0 as well leaves 4 of 43 successes flagged. A rule that already helped select two cases for correction cannot serve as independent ground truth for those cases.

### 3. How the small models compared

Correct decisions out of each column total, using source outcomes. No case in this table required a tie break at the zero threshold. The bowl column uses annotated endpoints. The additional clip-length comparison uses the number of frames through that endpoint. It is never fed into a vision model.

| Method | Bowls, 67 | Pens, 44 | ArmNet, 208 |
|---|---:|---:|---:|
| Clip length compared with typical lengths for each outcome | 37 | 39 | **185** |
| Pixels, last picture | 47 | 42 | 161 |
| Pixels, change from the start | 57 | 43 | 155 |
| MobileNetV3 Small, last picture | 58 | 41 | **178** |
| TinyCLIP, last picture with references | **63** | 40 | 164 |
| DINOv2 Small, last picture | 57 | **44** | 164 |

**Pens.** In [the wrist-camera data](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85), the first 44 unassisted pen attempts supplied examples and the later 44 supplied tests. The recorded terminal reward is the reference outcome. We excluded five interventions and eight other tasks. Files are an ordering proxy. We cannot confirm independent sessions. Reversing the two halves yielded 44/44 for both final-picture DINOv2 and pixels. An open gripper, a pen on a table, and an actual lift might be difficult to distinguish from another angle.

Reference choice matters. We repeated the forward comparison with 100 random subsets for each size. Each draw was without replacement. These are the same 44 test attempts each time. DINOv2's median number of errors was 4 with one example of each outcome, 1 with three, and 0 with six or twelve. With one per outcome the range was 0–21 errors. With six per outcome the range was 0–2. We chose this sensitivity test after seeing the perfect result.

**ArmNet.** We joined all 268 human-labeled SO-101 examples in [RoboJev](https://huggingface.co/datasets/josefchen/RoboJev-evals/tree/5605d71129e4407c85381d2cefbc3c71ed8eeb71) to [ArmNet's front-camera files](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/tree/087b1d4f42a4e2df4ca79a191a943a4f756865e7). All 268 outcome labels agreed. Six tasks had six successes and six failures available as references from different source session names. We excluded 20 cable clipping and 40 unclipping attempts lacking that support. The 208 scored attempts had 117 failures and 91 successes. The 72 reference recordings were separate. No exact end-image matches crossed reference and test in any main comparison.

ArmNet trims successful and suboptimal recordings at completion. That makes length an informative shortcut. The median failed clip was longer than the median successful clip on each of these six tasks. Counting successes and failures equally within each task and then averaging over tasks, length scored 87.0% and MobileNet 83.8%. A negative control using just the opening picture scored 50.0% for MobileNet. When we greedily paired failures with successes on the same task and controller, within 5% of the longer clip's duration, only ten non-overlapping pairs were available. DINOv2 and MobileNet using change from the start ranked the successful clip higher in 9 of 10 pairs each. Length scored 6 of 10 with half credit for ties. These are small descriptive comparisons. Tasks and sessions are clustered.

### 4. Would combining checks save review time?

On ArmNet the pixel and DINOv2 checks agreed on 87 failure flags. Of those, 11 were false alarms. For the same 87 reviews, distributed the same way by task, DINOv2 alone produced 10 false alarms and pixels alone produced 12. The checks disagreed 29 times, and both called 20 actual failures successes. The same agreement rule tied both methods in the bowl comparison at nine reviews and tied DINOv2 on pens at 23 reviews. The color and DINOv2 agreement check also tied DINOv2 at 18 bowl reviews.

A separate fixed budget took the highest-ranked fifth of each ArmNet task, rounding up. Of 43 reviews, DINOv2 surfaced 42 recorded failures, reviewing the longest clips surfaced 41, mean ranks of DINOv2 and pixels surfaced 41, and pixels alone surfaced 36. These were known failed attempts. We cannot translate this result into the number of incorrect labels a user would find.

### 5. Did the robot follow the instruction?

On ten successful [USC Koch cup moves](direction/README.md), the starting position gave away the requested direction eight times, even with a frozen picture. Checking movement at the endpoints supported only two. Measuring across quarters of the full clip raised that to five and skipped five. That method also agreed with the intended direction on three known failures. The test included 10 additional failures and 10 suboptimal recordings. We reversed instructions on the ten successes as a controlled test. Those artificial alternatives do not add new recordings. The movement and TinyCLIP agreement rule skipped every success.

## How this fits existing work

[Prior work and tested recount](landscape.md) covers Shisso's bowl judge and timing work, FailBench, MMPF, LeRobot, RoboJev, Qualia, and the request for an instruction viewer that LeRobot already merged. The strongest opportunity here is testing when a cheap reviewer can be trusted by showing its counterexamples. There is no evidence yet that builders would adopt another scoring tool.

**Recounts only.** Using published decisions, RoboJev-27B matched 200 of our 208 ArmNet outcomes and RoboMeter-4B matched 156. On the 67 bowl placements, Shisso's saved RoboReward-8B predictions matched 63, missing four successes. We ran none of those larger models. Their inputs, protocols, training histories, and thresholds differ. The released RoboJev protocol can use more views and frames. Matching a total is not evidence of equal capability.

## Decision and next test

There was no repeatable reduction in false alarms at the same workload across two sources, and consensus hid real historical errors. This study adds no automatic warning to Inspect.

Try the four-second window unchanged on footage from another camera or operator with **independently recorded outcomes**, marked resets hidden from the check, and attempts where the arm temporarily succeeds and then drops the object. Compare the last frame, both ends of the window, any positive, and three consecutive positives. Count false alerts on genuine successes and missed failures separately. If the window misses a failure the endpoint caught, keep it as an aid for humans to select frames instead of a pass/fail check. Stop this line if review workload does not fall across setups.

For implementation details, dependencies, and checks, see [REPRODUCE.md](REPRODUCE.md). [PLAN.md](PLAN.md) separates the initial protocol from follow-ups.
