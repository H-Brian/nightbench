# Rumi Robotics research agenda

[Rumi Robotics](https://rumirobotics.com/) is an independent robotics research lab. We use [Nightbench](README.md) to make our checks repeatable. Two topics have active studies. We also investigate software bugs as they arise and keep a short list of questions for future experiments.

[Research on the web](https://rumirobotics.com/research/) · [Search the research library](https://rumirobotics.com/library/) · [Browse the experiments](experiments/)

## Active research

### Robot learning and evaluation

**Which examples help an arm learn, and how can a builder tell whether it improved?**

In a [simulated pickup study](experiments/so101-next/), four evenly spaced demonstrations came within 0.1 percentage point of four chosen by a planner. The controller already knew the cube’s coordinates. We would repeat the comparison with a camera model that has to locate the cube, using equal training budgets and the same unseen starting positions.

[Changing the camera order](experiments/camera_routing/) also showed why we separate command predictions from completed tasks. A model’s prediction error rose sharply on recorded eraser movements. In a different model and task, each camera order produced one simulated cube lift in five starts. Those five starts leave the effect on pickup success unresolved.

In a [follow-up on unused camera inputs](experiments/camera_slots/), supplying a black picture changed the first shoulder target by a median 25.4° across 12 starts. In 20 separate simulated starts, the arm held the cube up 7 times with two images and 0 times with black added. On a second release, the command change exceeded a fresh random draw in 9 of 10 recorded windows. We have no task outcomes for that model. We are keeping this as a reproducible comparison until we have evidence that builders need a separate tool.

A smaller change gave a different result. When we [advanced one camera by one frame](experiments/camera_slots/LAG.md), arm prediction error increased in five of ten windows and decreased in five. We keep the [recording check](experiments/inspect_comparison/) separate from claims about model performance. The next practical test is whether a builder can use [Inspect](INSPECT.md) to identify a specific recording problem and decide what to do about it.

### Simulation and reality

**Which results survive a change in simulator or scoring rule?**

MuJoCo and Bullet disagreed on [35 of 256 simulated pushes](https://rumirobotics.com/#sim) when a hit meant finishing within 20 mm of the target. Changing the cutoff changes which pushes count. Neither simulator tells us on its own what a physical arm will do.

We haven’t run our own hardware trials. A future comparison could test a selection of cases where the simulators disagree alongside matched cases where they agree. We would report the final distances as well as the hit rates.

## Ongoing Field Notes

[Field Notes](FIELD_NOTES.md) cover specific software problems wherever we find them. Our first two trace a dropped picture through a training batch and check how rounding makes a still sensor appear to move. Each links to earlier work and reproducible tests. Our [video merge study](experiments/merge_intervals/) distinguishes read errors, wrong returned pictures and edits that fail even when commands load. We are investigating offline comparisons with original recordings as an optional Inspect feature. We also have an [external replication of the dropped-picture case](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929).

## Exploratory questions

These are ideas for future tests. The links give background on what prompted each question.

- **Small local models.** On one computer, can a compact model that receives [fresh images more often](https://rumirobotics.com/primer/#local) beat a larger model using older images? Compare pickups, response time and memory use.
- **Embodied intelligence.** If we [change the words](https://rumirobotics.com/primer/#views) and hold the scene fixed, will the arm pick the requested object? Swap the objects’ positions to test whether the arm simply favors one spot.
- **Autonomous improvement.** Can an arm use a previous miss to do better on a new attempt? Our [timing experiment](experiments/visual_timing/) used a fixed rule and tested no learning from mistakes.
- **Alternative architectures.** When can a small language model [selecting from a set of movement skills](https://rumirobotics.com/primer/#pretrained) match a model that predicts commands directly? Include a simple keyword rule for comparison.

## How we evaluate a result

1. Pick a decision someone building a robot faces. Check existing tools, open fixes and published tests first. State which unanswered question could change the decision.
2. Identify a simple comparison. Match the inputs, starting positions, time limits and scoring rule where the setup permits it.
3. Say which part of the system we tested. A changed command, a simulated pickup and a real pickup are different measurements.
4. Link the exact versions and explain which calculations can be repeated from saved outputs. Give credit for earlier reports.
5. Record failed attempts, uncertainty and conditions where the result might change. A single useful finding can stand on its own.

Have a reproducible example? [Open an issue](https://github.com/H-Brian/nightbench/issues/new) with public inputs, the software revision and what surprised you. Please omit private data and credentials.
