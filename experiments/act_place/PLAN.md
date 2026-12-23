# SO-101 placement protocol · December 23, 2026

Before scoring test starts, fix the following design. A validation policy with seed 7 completed 16 of 16 starts at 6000–6015 with clean labels. Exclude those scenes.

Use joint-state LeRobot ACT with VAE and 10-command chunks, 1,500 updates, 80 common training demonstrations and 10 separate calibration demonstrations. Use 101, 202 and 303 as model seeds and 32 paired test scenes per seed starting at 7000, 7100 and 7200. Primary test is 100 ms late, with 100 ms early and mixed timing as stress tests. The balanced mixture includes 240 ms early and late. Compare original, shifted and estimated repair. No outcome-based choice among seeds.

A success requires an opposed grip during a lift above 40 mm relative to the start, an opposed grip above 20 mm within 40 mm of target, then 15 consecutive final samples within 30 mm horizontally and 5 mm of start height, jaws open and grasp absent. Count all test starts. Compare wins and losses on paired starts. Inspect seed sensitivity. Advance to independent validation only if the primary repair improves completion by at least ten percentage points overall and in the same direction for all three seeds. No automatic product edits.
