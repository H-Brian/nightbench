# Does correcting command timing help an SO-101 place a cube?

**A 240 ms delay cut simulated placement to 17 out of 96. After timing repair, the arm completed all 96.** That was an exploratory result. When different demonstrations had different timing errors, the ACT policy completed 70 out of 96 placements. Correcting the commands before training raised that to 96. A uniform 100 ms delay cost much less. Repairing it moved completion from 95 to 96.

We followed the [earlier push test](../demo_budget/CLOSED.md) with a simulated six-joint SO-101. An action chunking transformer (ACT) observed the arm every 200 ms and issued ten successive joint targets. To count, the robot had to lift the cube in its jaws, carry it near the goal, and leave it there with the gripper open for the final 0.3 seconds. A cube still held above the goal failed.

## Matched starts

| Timing during training | As recorded | After repair | Gains / losses |
|---|---:|---:|---:|
| Original |95/96|Same training data|0 / 0|
| 100 ms early |95/96|96/96|1 / 0|
| 100 ms late · primary |95/96|96/96|1 / 0|
| Mixed offsets |70/96|96/96|26 / 0|

Each of three model seeds used 32 fresh starts. Every condition within that seed had the same starts. Mixing five offsets (−240, −100, 0, +100, and +240 ms) equally across the 80 training demonstrations produced 25, 24, and 21 placements. Repair recovered 7, 8, and 11 respectively. Of the 26 misses, 13 never registered a lift and 13 satisfied lift and carry but missed the final placement rule. Starts share policies and all policies share demonstrations. This is a small paired experiment.

**The [primary test](PLAN.md) failed the advance rule.** The 100 ms late condition had only one failure, leaving little room for improvement. A secondary precision check added a 10 mm limit on the very last position while retaining all original requirements. By that measure the late-command policy went from 86 to 93 successes. The mixed policy went from 49 to 93. This tighter check was added after the primary run.

## Two follow-up tests

**Does the magnitude matter?** We added [uniform 240 ms shifts](magnitude.csv) because the mixed condition included larger errors. Before repair, 240 ms early gave 84 placements and 240 ms late gave 17. Both reached 96 after repair. The late condition improved by 25, 32, and 22 placements across seeds. A large delay alone can therefore hurt this task. We cannot attribute the mixed result solely to variability. These follow-ups used the same scenes, without a new independent test set.

**Does the policy need a clock?** Removing elapsed-time features during both training and evaluation left the clean policy with 83 carries but zero placements. Only the early 100 ms model completed any placements (7/96). For mixed timing, correction raised carries from 17 to 78 but placements stayed at zero. These results depend strongly on the task design. Without the clock, a joint configuration can be ambiguous about which part of the movement should come next. This is a possible explanation, not a measured cause.

**Recommendation.** Keep timing corrections on copies and compare completion before adopting them. The primary test did not justify automatic repair. The next useful check is a policy that sees visual feedback or recent motion history and can reliably release the object without a scripted clock. All offsets were injected into simulated training records. We have no estimate of real fault rates or hardware benefit.

[Methods and reproduction](METHODS.md) · [Clocked trials](trials.csv) · [Without a clock](without_clock.csv) · [Large delays](magnitude.csv)

## Follow-up without a clock

Adding recent joint movement raised clean placement from 0 to 81 out of 96. Adding a camera tracker alongside movement produced 78 placements. [See the matched comparison, fresh starts, and timing tests](feedback/).

## A closer look at scene 7006

![SO-101 trajectory comparisons with and without a clock](replay.svg)

This is the first failed mixed-timing lift in the first test batch, selected for illustration. With a clock, the cube finished 174 mm from the goal before repair and 4 mm away after repair. Without the clock, the repaired policy brought it within 10 mm, but the jaws still held it. Replays in fresh simulator instances for all six paths matched the saved scores. The plot samples the simulator every 80 ms. We used every 20 ms step for scoring.
