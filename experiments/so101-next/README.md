# Nightbench Next · experimental SO-101 planner

[Open the Space](https://huggingface.co/spaces/H-Brian/nightbench) · [Planner file](Nightbench-Next.html) · [Video](Nightbench-Next.mp4) · [Recorded placements](collection.csv) · [Trial outcomes](trials.csv)

**Simulation only.** This is an early research tool. The controller received cube positions. We have not tested the planner on hardware.

What should you demonstrate next if you have time for only four more attempts?

For a tabletop pickup, give the planner the distances from the arm’s shoulder axis to the center of the cube. It suggests positions in centimeters. You can do this before training a model or scoring a single attempt.

**The practical finding.** Four guided additions beat four random ones by 75 successful lifts in 1,920 matched simulation trials. Four evenly spaced additions came within two lifts of the guided plan. Start with a checklist covering your working range. Treat personalized targets as an option when you already have a mix of recordings. This experiment does not establish a general advantage for personalization.

## Try it

Choose **Plan pickups** in the Space. For offline use, open [Nightbench-Next.html](Nightbench-Next.html) on GitHub, download the raw file and open the saved copy in a browser. It works offline. On a phone, tap **Edit distances** to replace the example. Set the near and far limits to a range you have independently verified for your own setup. The example limits come from simulation.

1. Measure the horizontal tabletop distance from the arm’s vertical shoulder rotation axis to the object’s center at the start of each attempt. Use one arm setup, task and object at a time.
2. Type those distances in centimeters, paste a list or import a simple CSV with a `distance_cm` column. Try `example.csv` to reproduce the first test set. No success labels are needed.
3. Select how many attempts to add. The default **Even spacing** follows the strongest simple baseline. Choose **Fill gaps** to tailor distances to the recordings already entered. Switching plans starts a new batch that includes any logged distances in its starting set. Generate a plan. For each target, choose an angle in your own verified working area. Try the pickup and record the distance you actually used even if the lift failed.
4. Export the checklist and the updated distances before closing the page. Reimport the recordings CSV for another session. The checklist CSV tracks proposed and actual distances separately. The on-screen data stays in memory only.
5. The optional printed sheet includes a cut-out ruler for working ranges up to 46 cm. Print at actual size and check its reference mark with a ruler. The tool neither checks physical reachability nor moves a robot. Never run simulator commands on hardware.

In **Test results**, switch the success rule and click one of 24 starting sets to inspect the actual placements, including failed teaching attempts. You can open any of these eight starting distances in the planner. The archived pool and the newly generated examples are distinct experiments. **Related work** links to the closest systems and their methods.

Watch **Nightbench-Next.mp4** for two matched physics replays. They are the first disagreements in each direction using exact positions, scenes 241007 and 241393. These are intentionally contrasting examples. The full results include every trial.

## Run the planner in Python

Python 3.12 was used for the study. The distance planner itself uses only the standard library.

```sh
python recommend.py --low 16 --high 39.5 --count 4 --csv example.csv
python recommend.py --low 16 --high 39.5 --count 4 20 21 24 26 27 29 30 31
python recommend.py --low 16 --high 39.5 --method fixed --count 4
```

The Python command defaults to filling gaps. The browser starts with even spacing. The gap planner on the example CSV gives 39.5, 23.2, 16.0 and 37.3 cm in that order. The CLI accepts up to 20 targets. The interactive version supports up to 12 per sheet. We tested batches of four following eight attempts.

**Fill gaps** finds the point whose nearest existing distance is farthest away on a 1 mm grid. It adds the point to a temporary list and repeats. If there is a tie, the nearer target wins. Empty lists start near the middle. Identical distances count only once for placement. The method treats all angles equally. The nearest-distance output is a spacing measurement in centimeters. It does not estimate your success probability.

**Even spacing** distributes a fixed number of targets from the near limit to the far limit. It ignores your previous recordings and may recommend a repeat. One requested target lands in the middle. The tested four-target checklist was 16.0, 23.8, 31.7 and 39.5 cm. The **Random** control used natural simulator resets within the same limits. Those distances have more samples near the middle than a uniform ruler would.

For the exact [SO-101 Nexus dataset schema](https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/blob/cec436ea9b8d585769331aeb5d25ff062767164b/meta/info.json) used here, the optional extractor reads first-frame object coordinates from local LeRobot Parquet shards.

```sh
python -m pip install duckdb==2.0.1
python dataset_distances.py /path/to/dataset > distances.csv
python recommend.py --low 16 --high 39.5 --csv distances.csv
```

It assumes the Nexus world frame in meters, the pivot at (0.0388353, 0), and object_pose_0 and object_pose_1 as the object's x and y. The extractor rejects mismatched names and dimensions. It cannot independently check your coordinate frame. With real cameras, a different simulator or missing object positions, supply measurements in centimeters. The tool does not infer cube location from images.

## Did it work?

We used [SO-101 Nexus](https://github.com/johnsutor/so101-nexus) 0.9.1 and MuJoCo 3.17.0 on CPU. Success means the two fingers were pinching the cube while it was more than 5 cm above its initial height. A stricter check requires at least ten consecutive qualifying steps, equal to 0.2 seconds.

### How to read the numbers

An example is one attempt showing the robot what to do. A controller is the program that learns a movement from its examples. A test scene starts with a fresh cube position and its own randomized setup. For each starting set we trained four controllers on the same original eight attempts, either unchanged or with four more. We gave all four the same 80 test scenes. We did that 24 times, with a new starting set and new test scenes each time.

In the main experiment we selected placements before generating any of the new recordings. We used only initial distances, then recorded new simulated attempts. A teacher fitted to [John Sutor's 50 simulated SO-101 pickups](https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/tree/cec436ea9b8d585769331aeb5d25ff062767164b) demonstrated the motions. A student learned from the issued commands. Neither the planner nor the student used success scores.

| Plan | New · exact position | New · position error | Archive · exact position |
| --- | ---: | ---: | ---: |
| Starting eight | 1,727 / 1,920 (89.9%) | 1,578 / 1,920 (82.2%) | 1,459 / 1,920 (76.0%) |
| Four more at random | 1,813 / 1,920 (94.4%) | 1,650 / 1,920 (85.9%) | 1,630 / 1,920 (84.9%) |
| Four evenly spaced | 1,886 / 1,920 (98.2%) | 1,712 / 1,920 (89.2%) | 1,788 / 1,920 (93.1%) |
| Four to fill gaps | 1,888 / 1,920 (98.3%) | 1,718 / 1,920 (89.5%) | 1,702 / 1,920 (88.6%) |

Differences below are percentage points with 95% paired intervals. A positive number favors the gap plan.

| Comparison | New · exact position | New · position error | Archive · exact position |
| --- | ---: | ---: | ---: |
| Fill gaps vs. starting eight | +8.39 (+5.52 to +12.34) | +7.29 (+4.64 to +10.89) | +12.66 (+9.69 to +15.68) |
| Fill gaps vs. four more at random | +3.91 (+2.66 to +5.31) | +3.54 (+2.24 to +5.10) | +3.75 (+0.83 to +6.61) |
| Fill gaps vs. four evenly spaced | +0.10 (-0.42 to +0.57) | +0.31 (-0.52 to +1.15) | -4.48 (-7.81 to -1.93) |

The only primary comparison was filling gaps against four random additions, using new demonstrations and exact positions. The improvement was **3.91 percentage points**. The estimated 95% interval was **2.66 to 5.31**. The gap plan beat random on 20 of the 24 starting sets, tied on three and lost on one. Its sustained lifts also increased from 1,804 to 1,887. The study met both parts of the planned criterion. Against the eight original attempts the improvement was 8.39 points. This last comparison includes the effect of collecting more data at all.

The main comparison against fixed spacing gave **+0.10 percentage points**, with a 95% interval from **−0.42 to +0.57**. Gap filling won on seven starting sets, tied on 14 and lost on three. Among individual scenes it won on 11 and lost on nine. That leaves little evidence of a gain from personalization on this task.

### What happened at different distances?

The farthest quarter of test positions contributed 61 of the 75 extra successes against random. Of 480 far starts, the original eight achieved 344 lifts, random achieved 395, filling gaps achieved 456 and even spacing achieved 457. Neither middle quarter separated the three enlarged training sets. This breakdown was exploratory and does not isolate the causal effect of one particular placement.

**Were the gains mostly a result of including extreme positions?** In an extra check we removed the 60 test scenes outside 16–39.5 cm. Of the remaining 1,860 scenes, the guided plan completed 1,854 lifts, even spacing completed 1,852 and random completed 1,797. The guided lead over random was 3.06 points (95% interval 1.91 to 4.37). Limiting the test to the planning range preserved the pattern. This check used the true initial location and resampled complete starter groups, weighting by the number of eligible scenes. See `exploratory.json` and `sensitivity.py` for these results and the spacing and repeated-ID checks.

### How the three checks differ

- **New attempts.** Draw 600 possible placements for each starter, choose the first eight eligible for the base set and the next four for the random plan. For a requested placement use the nearest still available distance from that block. The average absolute difference from requested position was 0.76 mm for the gap plan and 0.75 mm for even spacing. They shared 37 of their 96 additional scenes. The common starters and shared additions were recorded once. In total, 440 unique attempts were performed. We retained all nine failures. The four-try budget counts attempts, not only successes.
- **Position error.** Rerun those same controllers on the same scenes. Perturb the coordinates given to the arm with independent Gaussian errors of 5 mm standard deviation per horizontal axis. All methods receive the identical error in each scene. This is a hypothetical error model. It is not a camera measurement.
- **Archive.** Fit the same kind of controller directly to subsets of the original 50 recorded attempts without generating teacher commands. Draw 24 different permutations and use the first eight for each starter. Match requested additions to the remaining 42, or take the next four for the random control. All 50 previously recorded pickups were successful. Across 96 additional slots the even plan reused only nine distinct episodes. Filling gaps used 28 different episodes, while random used 42. The gap method actually left a smaller average worst-case spacing on the 1 mm grid (1.85 cm versus 2.58 cm), yet even spacing won by 86 lifts. Particular demonstrations may matter as much as their coordinates. This spacing analysis was added after evaluation. The largest miss between requested and matched distance was 41.1 mm for a fixed target. Test on 1,920 other scenes. This is a retrospective check on a reused source, so it cannot establish independent generalization.

The total of 23,040 student trials is 24 starting sets × 80 scenes × 4 methods × 3 checks. There are 3,840 distinct test scenes across both evaluation grids. None have the same starting x and y as a training example. The interval calculation resamples 24 whole paired starter groups with replacement 20,000 times. Each group includes the four controllers and their 80 scenes. The resulting 95% intervals describe variation across these groups, conditional on this teacher, source pool and simulator. Only the primary contrast was used for the planned decision. The remaining intervals have no multiple-comparison adjustment.

### Limits and next test

The controller knows the starting coordinates. It uses the bearing to set the base rotation and a local quadratic regression on distance to produce the six motor commands over time. The learner favors recorded distances near its current request. It has no camera, visual feedback or ability to recover once it starts. The demonstration generator belongs to the same model family, so fitting its smooth commands may be easier than imitating human demonstrations. Collecting the teacher examples measures a simulated placement strategy, with no evidence yet for reductions in human time, manual recording cost or physical failure rate.

The arm and its gripper, object, camera assumptions, starting distribution and teaching style were fixed. No deployed or physical robot was used. A useful next test would train a camera-based policy with a fixed number of human attempts at evenly spaced and personalized locations. Match angle and orientation as well as distance at evaluation, and count aborted recordings and time spent setting up.

## External check on a different physical arm

We recounted [480 published physical trials](https://github.com/SIRLab-RobotArm/indy7-act-spatial-coverage/blob/69c0fd61b3e1885bb485efb532152c027a501429/experiment/evaluation/main_recollection_20260817/results/rollouts.csv) from [SIRLab's Indy7 ACT spatial coverage study](https://huggingface.co/datasets/SIRLab-HGU/indy7-act-spatial-coverage). The task was grasping an upright pipe using an overhead camera. Each condition includes three model IDs. We used all 480 distinct eligible, non-mock trial IDs and the authors' final success field, which includes five corrected rows.

| Teaching examples | Training positions | All physical trials | At unseen positions |
| ---: | ---: | ---: | ---: |
| 60 | 1 | 15 / 120 | 0 / 60 |
| 60 | 3 | 74 / 120 | 27 / 60 |
| 60 | 9 | 96 / 120 | 44 / 60 |
| 180 | 9 | 116 / 120 | 58 / 60 |

Spread mattered for this published task even at the same count of demonstrations. The researchers did not test the Nightbench planner. We verified the arithmetic, without rerunning the physical trials, retraining their models or rescoring video. It is a separate piece of evidence about spatial coverage. The [training data card](https://huggingface.co/datasets/SIRLab-HGU/indy7-act-spatial-coverage) also makes an important distinction for counting examples. Its 880 episodes derive from 220 underlying recordings.

Run `python indy.py` to download and verify the pinned source table or pass `python indy.py /path/to/rollouts.csv`. See `indy.json` for the digest and counts. The source CSV stays with the authors.

## Prior work

- [Stanford Mulligan](https://mulligan.page/) prioritizes previous failures and fills the remaining budget by selecting distant starting states. [Algorithm 2](https://mulligan.page/assets/paper.pdf#page=5) already contains the farthest-point principle. Nightbench tests a one-coordinate version of that coverage idea without a failure signal.
- [DreamCoach](https://github.com/liamlangedev/Dreamcoach/blob/main/coach/src/teach_task_coach/coverage.py) prioritizes cells with labeled failures and no kept examples. Its [guide](https://github.com/liamlangedev/Dreamcoach/blob/main/coach/README.md) describes the SO-101 workflow.
- [ORBIT](https://github.com/Rahillasne/Orbit) profiles LeRobot datasets and [ranks collection requests by task](https://github.com/Rahillasne/Orbit/blob/main/orbit/profile/report.py#L25-L62).
- [UT Austin GUILD](https://robin-lab.cs.utexas.edu/guild2026/) combines task proposals with estimates of how demonstrations affect the intended deployment to allocate a collection budget.
- [A real SO-101 cylinder-to-bowl experiment](https://github.com/Angdupsilon/failure-driven-il#results) reported 8 of 20 successes both before and after 20 targeted additions. Starting poses were imperfectly matched and a random control was not run. It is a caution about technique, gripper timing and small samples.

Nightbench's contribution here is a reproducible, matched test of simple guidance, plus a planner and printable field sheet that need only measurements. The general idea of guided collection has clear precedents.

## Reproduce or audit

All paths below start at the extracted package root. Use Linux, Python 3.12 and normal assertions. Install the pinned dependencies in a fresh environment. For the offline check you need only NumPy, and the planner tests require only standard Python.

```sh
python -m pip install numpy==2.3.5
python -m unittest test_planner test_stats
python verify_tables.py
python build.py
```

The quick check verifies the protocol lock, recommendations, matched recordings, test IDs, per-scene scores and uncertainty intervals using the compact CSVs. Per-step physics logs are excluded from Git. To check the scoring at every one of the 226 steps, rerun the simulator below. The local file lock records the design before generating the demonstration runs. It is not an externally timestamped preregistration.

For a full repeat, `design.py` fetches the pinned 4.4 MiB Parquet file and checks its SHA-256 digest if it is not already available as `original.parquet`. No videos or original source shards are included.

```sh
python -m pip install -r requirements.txt
python design.py
python experiment.py --jobs 4
python check_source.py
python audit.py
python sensitivity.py
python replay_check.py
```

Start with a fresh checkout. Repeating the experiment requires the dependency versions listed in this directory and a little over 30 MB of free space for logs in addition to the dependencies. If a run stops early, `python experiment.py --jobs 4 --resume` can finish missing result files. The simulation writes to the ignored `results/` directory.

The source check verifies that removing the outcome traces leaves all 96 new-data fits unchanged. The replay check regenerates all 440 teacher command sequences from the original source and runs 12 teacher attempts and 36 student trials through the public Gymnasium interface. In the initial run all 10,848 step outcomes and lift heights matched the logged physics.

The command `python bank.py` can regenerate the candidate scenes in a separate worktree. The shipped bank and choices are checked by the lock. The dense simulator logs generated in `results/` are used to generate `summary.json`, `trials.csv` and `collection.csv`. Simulation can be sensitive to software versions and numerical differences across machines. The HTML and README generators include checks for this study's numbers. If a new run differs, report its own audited tables and investigate before labeling it a reproduction.

Optional tooling includes `python check_ui.py` with Playwright and Chromium installed, and `python video.py` with EGL rendering, FFmpeg/libx264 and Inter or DejaVu Sans. Browser checks use `CHROME_BIN` if set. The movie uses lighter materials and simplified meshes only for display. It verifies all replayed heights and success flags against the original physics logs.

### File guide

- `recommend.py`, `dataset_distances.py`, `example.csv` provide the usable local tools.
- `plan.md`, `LOCK`, `choices.json`, `bank.npy`, `archive_xy.json` describe the protocol, frozen inputs and requested locations.
- `design.py`, `bank.py`, `learn.py`, `bench.py`, `experiment.py` prepare data and fit and test controllers.
- `collection.csv` includes each actual starter and addition, keyed by its set. Repeated IDs across plans within a set indicate shared recordings. `trials.csv` gives all 23,040 individual outcomes.
- `summary.json` contains group counts, paired comparisons, intervals and the distance breakdown. A full rerun creates the underlying NumPy files in `results/`. In a test log, the grip indicator is evaluated only when the cube has been raised over 5 cm.
- `planner.html` is the source template. Open **Nightbench-Next.html** for the interactive version. `build.py` rebuilds it. `report.py` writes this README using the audited numbers.

Original Nightbench code is available under LICENSE-Nightbench. The [underlying dataset](https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm) is credited to John Sutor and marked Apache-2.0 by its publisher. External tools and source materials retain their own terms.
