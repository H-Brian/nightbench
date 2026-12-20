# Rumi Robotics research programs

Rumi Robotics studies how affordable robots learn and act. Nightbench is the open-source toolkit we build along the way. Each line of research can lead to a different conclusion. The questions below describe proposed comparisons. Links point to what we have actually tried or explained.

[Research on the web](https://rumirobotics.com/research/) · [Search results and evidence](https://rumirobotics.com/library/) · [Independent Field Notes](FIELD_NOTES.md)

## The limits of small models

**How far can a robot get with a model running on an ordinary computer?**

Run the same pickup on one computer with no cloud inference. Give a compact model a fresh camera image more often, then compare it with a larger model working from older images. Include a run where nothing moves. Count completed pickups and missed changes. Record the computer, peak memory and the delay from seeing the cube to changing course. Report training costs separately.

[SmolVLA camera tests](https://rumirobotics.com/camera-views/#models) — Our CPU runs tested camera order. They leave the speed and size question open.

## Robot learning

**Which examples help an arm learn a skill with less practice?**

Give two copies of the same model the same eight examples. Add four demonstrations selected by a planner to one copy and four evenly spaced examples to the other. Try new cube positions. Keep training time and the number of examples equal. Count pickups on the same unseen starts. Repeat with a camera model that has to locate the cube.

[Compare the pickup plans](https://rumirobotics.com/#pickup) — In our simulator, even spacing came within 0.1 percentage point of the planner. The controller already knew where the cube was.

## Embodied intelligence

**When you change the instruction, does the arm reach for a different object?**

Keep the scene and starting position fixed. Change only the requested color. Then swap the objects’ positions and try the same words again. Compare with always reaching for the nearest object. Score which object the arm approaches, which it grasps and which it places. A changed command alone cannot establish that the robot chose the requested object.

[See what camera order changed](https://rumirobotics.com/primer/#views) — In our camera study the words stayed fixed. Changing the requested object is a separate test.

## Simulation and reality

**Which results survive a change in the simulator or the scoring rule?**

Run the same starting positions and movements in two physics engines. Pick a target size before scoring. Inspect every disagreement, then vary the target size. Keep both the final distances and the pass rates. A future hardware check would replay a small set of disputed cases and matched cases where both engines agree.

[Move the scoring threshold](https://rumirobotics.com/#sim) — MuJoCo and Bullet disagreed on 35 of 256 simulated pushes at a 20 mm threshold. We have yet to run physical trials.

## Autonomous improvement

**Can a robot notice a miss, recover and use the experience on its next attempt?**

Move a cube during a reach. Compare a fixed plan, a fresh camera check and a retry after a failed grasp. Then try a new scene with and without a record of the last miss. Give every strategy the same time budget. Count recoveries, time lost on unnecessary retries and cases where the correction spoils a successful attempt.

[Explore the timing experiment](https://rumirobotics.com/camera-views/#timing) — A simple gripper recovered after some pushes if it looked again late enough. It followed a fixed rule. It did not learn from the miss.

## Alternative architectures

**When can several simple tools do the job of one larger AI model?**

Compare a single model that sees the scene and predicts movements with a small local language model that selects from a fixed set of movement skills. Add a simple keyword rule using those same skills. Give each system the same camera views, starting positions and time limit. Count completed tasks, track delays and include the effort needed to write or train the skills.

[See how planning and movement fit together](https://rumirobotics.com/primer/#pretrained) — The primer explains the two approaches. A direct comparison under a shared computing budget is still open.

## How we evaluate a result

1. Pick a decision someone building a robot faces. State what would change that decision.
2. Identify a simple comparison. Match the inputs, starting positions, time limits and scoring rule where the setup permits it.
3. Say which part of the system we tested. A changed command, a simulated pickup and a real pickup are different measurements.
4. Link the exact versions and explain which calculations can be repeated from saved outputs. Give credit for earlier reports.
5. Record failed attempts, uncertainty and conditions where the result might change. A single useful finding can stand on its own.

Have a reproducible example? [Open an issue](https://github.com/H-Brian/nightbench/issues/new) with public inputs, the software revision and what surprised you. Please omit private data and credentials.
