# Nightbench | Can the judge tell when to stop?
Research priority • 22 December 2026

See [related work and scope](../bin_checks/AUDIT.md) and the [paired 3D follow-up](../bin_checks/). The follow-up tests scoring rules, not the classifiers below.

A cube held above its destination can look identical from overhead to a completed placement. In all 500 matched pairs the horizontal-only classifier gave exactly the same score to both. Changing its threshold cannot separate these pairs. Test release and placement separately before trusting a stop signal.

## Two different kinds of evidence

The included episodes.csv is from the Nightbench Success Signals archive (derived/episodes.csv). We re-counted first signals from published day and night SO100 model replays with physical camera roles aligned at 10 Hz. Cutting playback 1, 2, 3, or 4 seconds before marker onset (including the cutoff frame), the day model had already fired in 10, 10, 5, and 5 of ten night recordings. The reverse direction and both same-source checks each yielded zero at every cutoff. These are repeated cuts of the same clips. Button timing cannot establish task completion. No new video inference was run.

## Scripted benchmark

Each column counts success calls out of 500 per row. Only the first row should pass.

|Outcome|Easy training|Hard training, horizontal only|Hard training, all sensors|All sensors, lower threshold|
|---|---:|---:|---:|---:|
|Placed|500|166|433|466|
|Still held 5 mm up|500|166|3|5|
|Edge outside by 0.1–3 mm|499|0|42|107|
|Never lifted, far away|0|0|0|0|

Lowering the threshold gained 33 true placements at the cost of 65 additional near misses and two additional held cubes accepted. The last column is exploratory. It uses the fifth percentile of scores on 500 separate synthetic successes. Other columns use >0.5.

Install with `python -m pip install -r requirements.txt` in a fresh Python 3.12 environment in this directory. Run python run.py with numpy 2.3.5, pandas 2.2.3, and scikit-learn 1.8.0. Predictions include exact state summaries and noisy features in mm. Seeds identify paired scenes. Training uses 1,000 scenes per class, calibration 500, and test 500, all disjoint. Easy negatives are distant drops and failed pickups. Hard training replaces distant drops with near misses and adds held cubes. Class balance and training size also change.

A separate rule checks scripted trajectories for a grasped lift of at least 20 mm and three final released, grounded samples with the entire 20 mm cube within a 40 mm strip. Assertions compare this rule to intended outcomes. Forests receive only noisy absolute horizontal displacement (2 mm Gaussian noise before taking magnitude), final height, and peak lift (1 mm noise each), or horizontal displacement alone. Paired cases share noise. No physics, images, or independent human review. Test and training follow the same generator for hard models. Failed grasps here are easy because the cube stays far away. These rates do not estimate real robot performance.

## Next physical test

Freeze checkpoint, input order, and threshold before scoring. Collect 30 distinct attempts per category across three sessions, including failed grasps starting near the target. Use synchronized side and overhead video with a scale. Two reviewers blinded to predictions independently mark lift, release, full containment, and 0.5 seconds of rest. Record first completion frame and retain unresolved cases separately. Score any trigger on a failed attempt, early triggers on eventual successes, and missed completions separately. Report by session and failure type. Keep automatic stopping disabled during collection.

## Physics follow-up
Run python physics.py with pymunk 7.4.0 and the versions above. This rebuilds the original forest unchanged and scores 1,000 seeded 2D drops from 30 mm above the table with varied tilt, offset, and lateral velocity. Lift assumed. After one second check rest and measure maximum corner overhang in mm. Sensor noise follows the pilot. At 0.5 accepted 504/601 inside, 24/172 overhanging by up to 3 mm, and 1/227 farther outside. Only placement after release is tested.

Run `python physics.py` then `python verify.py` to regenerate and check the main counts. The physics script imports run.py, which trains the models and writes predictions.csv before the drops run. Use a clean directory since both CSV outputs are overwritten. The earlier recording analysis uses saved summaries only. [Day model](https://huggingface.co/alexis779/so100_cube_rectangle_day_reward_classifier/tree/cdeb5fd627e0e83e92be3323fd933a5a1d703c7e) · [Night model](https://huggingface.co/alexis779/so100_cube_rectangle_night_reward_classifier/tree/129921eedd133a3d38efbd44eb24857db6a41d7d)
