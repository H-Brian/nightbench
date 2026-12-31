# NB-018 · Can a camera tell when a part will fit?

December 29, 2026 · H-Brian · Independent simulation study

**Use two marks to check whether a push is worth trying. Measure clearance separately if it matters.** With the camera tilted up half a degree, the marks caught 44 jams missed by a fixed line. They also rejected six parts that would have passed. Of the 99 accepted parts, 39 had less than the intended 2 mm clearance.

[Try the camera](https://rumirobotics.com/research/briefs/camera-clearance/) · [Compare six replays](https://rumirobotics.com/research/briefs/camera-clearance/replay/) · [Code, data, and verification](https://github.com/H-Brian/rumi-research/tree/17916ea9cc59acabd90e84b2cc58e189b606bc84/studies/camera-clearance) · [Counts](summary.json)

## The camera test

We placed a 50 g disk at 15 positions for each of 12 thicknesses. A simulated camera saw the disk and two marks 30 mm above the table. One rule checked its top against those marks. The other used the original middle of the image. Both simulators tried the push regardless of what the camera recommended.

At a 32 mm opening, both engines finished every push on the 105 thinner parts and stopped every push on the 60 thicker parts. The table shows decisions on those same 165 placements at 320 × 180. The 15 exact fits form a separate check. MuJoCo blocked all 15 and Bullet passed all 15 at both step sizes.

| Camera tilt | Fixed line, successes / jams | Two marks, successes / jams | Useful pushes skipped by marks |
| --- | ---: | ---: | ---: |
| Down 0.5° | 15 / 0 | 60 / 0 | 45 |
| Level | 73 / 0 | 73 / 0 | 32 |
| Up 0.5° | 105 / 44 | 99 / 0 | 6 |

At 640 × 360 with the camera tilted up, the marks kept only 45 useful pushes. A gray disk or a missing marker produced an unknown reading in all 762 separate control images. The study assumes that the part is staged and the hand has cleared it.

## What survives a change of simulator?

We reused 201 placements from 686 simulated hand trials. Of these, 107 passed the original lift, carry, and placement task. Both engines completed the next push on the same three of those 107 at the 32 mm opening. All 107 crossed a 70 mm opening, but the part also had to stay in its lane and settle.

| Step at 70 mm | MuJoCo passed | Bullet passed | Both passed | Engines disagreed |
| --- | ---: | ---: | ---: | ---: |
| 1 ms | 68 | 72 | 56 | 28 |
| 0.5 ms | 74 | 60 | 48 | 38 |

Only 32 passed in both engines at both steps. An upright Bullet control failed to settle at 1 ms and a tilted MuJoCo control exceeded the 1 mm overlap limit at 0.5 ms. Only the push was independently implemented in Bullet. The earlier hand placements came from MuJoCo. These are repeated simulations of one fixture, with no physical validation or independent lab replication.

The original [CyberStudio pinch task by CyberOrigin](https://github.com/CyberOrigin2077/CyberStudio/tree/a2e99a60cf0aef9705c2c4a3762cd70fcf099c88/CyberAgent/cyberstudio/play/levels/pinch) tests a different task. Rumi Robotics added the receiving station, new disk thicknesses, camera, and second simulator. See the [source notice](https://github.com/CyberOrigin2077/CyberStudio/blob/a2e99a60cf0aef9705c2c4a3762cd70fcf099c88/NOTICE) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for covered data.
