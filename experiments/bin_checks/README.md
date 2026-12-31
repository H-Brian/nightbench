# Is the cube in the bin, or still falling?

**Wait for the cube to settle before using a success signal to stop recording.** In MuJoCo a position rule fired on 86 of 128 releases. In 83 of those it fired before we first sampled the cube near floor level. In Bullet it fired on 81 releases, 78 early. An early signal can precede a perfectly good landing. It does not tell us that stopping a real arm would spoil the placement.

## What changed the verdict?

We ran each release in both engines. Each column below scores the same 128 starts. The rows compare different questions about the same trajectories. A flip is a paired disagreement, even when overall totals are close.

| Check at 480 Hz | MuJoCo passes | Bullet passes | MuJoCo only | Bullet only |
|---|---:|---:|---:|---:|
| A · center inside a circle below rim, final sample |83|78|6|1|
| B · inside square, near floor, and slow, final sample |90|90|0|0|
| All corners inside and settled over final 0.2 s |90|85|5|0|
| Same with 0.05 mm horizontal allowance, exploratory |90|90|0|0|

**Change the scoring rule alone** and 7 MuJoCo and 12 Bullet final verdicts switch from fail under A to pass under B. A circle excludes parts of a square bin. Both the shape and the settling conditions change, so this comparison does not isolate one cause.

**Check the scale of a disagreement.** All five strict disagreements were Bullet corners extending 1.30–19.35 micrometers into a wall. The 0.05 mm allowance was added after seeing this. A 0.01 mm allowance left three disagreements. At 960 Hz the strict rule produced four disagreements, 0.01 mm left two, and 0.05 mm left none. Rule A still disagreed across engines on nine starts at 960 Hz. No universal tolerance or engine ranking follows.

**Try a simple control.** Six consecutive A hits eliminated the observed pre-floor triggers at both rates, but at 480 Hz reduced the number of triggers from 86 to 84 and 81 to 79. Four Bullet triggers still failed the strict endpoint check. B had zero early triggers at 480 Hz and two in MuJoCo at 960 Hz. We sampled at 60 Hz. Floor proximity means the lowest corner is within 1 mm vertically of floor height, even outside the bin. It is not a contact sensor.

## Scope and reproduction

See the [plan](PLAN.md) and [reuse audit](AUDIT.md). These are adapted rules on a common scene, not the native project environments. This extends [our earlier push study](../../evidence/engines/) with time and scoring controls. No robot, learned judge, camera, noise, or physical validation. A frozen one-dimensional classifier from the [previous strip task](../success_judge/) cannot represent square corners or rotation. We kept both deterministic rules fixed across engines instead.

A 30 g, 25 mm cube starts above a 100 mm square opening with 50 mm walls. The floor extends outside the walls. Gravity is 9.81 m/s². Nominal sliding friction is 0.5625 (Bullet multiplies 0.75 per surface). Contact solvers, friction response, and penetration differ. A uses a lower center bound of −8 mm relative to floor height. B assumes no arm contact. See run.py for exact settings. The reference is a separate geometric test on the same engine states, not independent physical evidence. The 16 centered and 16 outside controls passed their expected checks. Remaining starts sample the positive quadrant with lateral velocity and yaw. Rates describe this designed sample only.

From this directory use Python 3.11 on Linux. The initial Python 3.12 Bullet source build lacked clang++. The 3.11 wheel worked. A positional argument error in body creation was corrected before results. Repeating the run reproduced the CSV byte for byte here. Other platforms can differ near boundaries.

```sh
python check.py
python -m pip install numpy==1.26.4 pybullet==3.2.7 mujoco==3.3.7
# Regenerates results.csv in place
python run.py
python check.py
```

[Rows](results.csv) use meters, seconds, and radians. First, six, and floor are one-based sample numbers, zero if absent. Clearance is minimum horizontal margin, gap is maximum absolute bottom displacement from floor height, and peak speeds cover the final 13 samples. The [recount](summary.txt) prints triggers, strict false positives, strict misses, and early triggers in that order. End rows use the last sample. The recount checks aggregate counts from summaries. Regenerate to inspect the dynamics.
