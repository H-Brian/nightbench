# NB-016 · Does a backup marker help when the first disappears?

December 27, 2026 · H-Brian · Rumi Robotics

**A backup helped only when it remained visible and the cube was identifiable.** The earlier [one-marker experiment](../gripper-drop/README.md) missed the same four falls in both physics backends. A second marker recovered all four on replay. Those cases informed the experiment, so we kept them separate from the fresh trials.

## Fresh trials

Each row shows counts per backend. Jolt and GodotPhysics3D used the same 32 pairs of releases and retained loads. Each view repeats those motions. Both rules below check whether a second orange region makes the target ambiguous.

| View | One marker, falls caught | Two markers, falls caught | Two markers, false alarms | Two markers, unknown outcomes |
|---|---:|---:|---:|---:|
| Clear | 32/32 | 32/32 | 0/32 | 0/64 |
| First marker hidden briefly, small orange patch nearby | 0/32 | 32/32 | 0/32 | 0/64 |
| Both markers hidden | 0/32 | 0/32 | 0/32 | 64/64 |
| Two similar orange objects | 0/32 | 0/32 | 0/32 | 64/64 |
| Cube hidden | 0/32 | 0/32 | 0/32 | 64/64 |

The 100 ms cover broke every three-frame view of the first marker during flight. The second marker could supply a complete window. Its first correct alert came a median 75 ms after onset. Alerts continued to or beyond the reference end on 13 of 32 falls in Jolt and 5 of 32 in GodotPhysics3D.

**Unknown is a separate outcome.** When there is no alert, even one missing decision makes the episode unknown. A fall without an in-flight alert still counts as a miss. Without the object check, two similar orange objects caused false alerts on 31 of 32 retained loads per backend. Refusing to choose avoided those alerts but left all 32 falls undetected.

## Decision

Test the same comparison on recordings with independent reference timing. The setup used simulated support jaws, 20 Hz color projections and 120 Hz contact and motion references. It cannot establish real-camera performance or justify automatic stopping.

A second local run reproduced all 1,120 rows of sampled decisions and reference intervals. Jolt sometimes listed the same contacts in a different order. The two backends share cases and rendering, and this was an internal rerun.

[Interactive comparison](https://rumirobotics.com/research/briefs/two-gripper-markers/) · [Pinned study, analysis plan and code](https://github.com/H-Brian/rumi-research/tree/953d44dac7c69fb1207bc27b8c66e2be2acc7f26/studies/two-gripper-markers) · [Saved counts](summary.json)
