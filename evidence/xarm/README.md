# Which demonstrations should an arm practice?

**An xArm trained on the 160 highest-scoring examples reached its goal more often than one trained on all 640.** It also made larger errors when asked to copy recorded commands. If the goal is to learn to push, test how often the cube reaches the target as well as how closely the arm imitates the examples.

A demonstration is one recorded push. Each model learned to predict the arm’s next move, then controlled a simulated arm for 25 moves on unseen layouts. A hit means the cube got within 5 cm of the target after a move. The last column counts only pushes that ended in range.

| Training examples | Hits out of 800 | In range at finish |
| --- | ---: | ---: |
| All 640 | 317 (39.6%) | 301 |
| Random 160 | 262 (32.8%) | 216 |
| 160 sampled from the same stages as the top group | 437 (54.6%) | 405 |
| 160 highest recorded scores | 489 (61.1%) | 458 |

### Why the third row matters

Better attempts were concentrated late in the collection. For every 100 consecutive recording numbers, we counted how many were in the top group and drew that many at random from eligible examples in the same block. This comparison keeps the mix of early and late examples similar. It reduces the advantage of selecting by score from **21.5 to 6.5 percentage points**. We used the recording numbers as an approximate guide to order. Initial difficulty and other differences can still matter.

We repeated training ten times per group and reused 80 fresh layouts for each run. The top group beat all 640 examples in ten of ten runs and beat the order-matched group in nine. Approximate 95% intervals for the two differences are +12.50 to +30.75 points and +0.13 to +13.13 points. We estimated them by drawing new samples from the runs and layouts separately. One layout began within 5 cm. Excluding it changes the first difference to +21.77 points.

The average command error on recordings left out of training rose from 0.3125 for all examples to 0.3725 for the best quarter. The recordings include mistakes and early learning. Copying those commands more closely can be a different goal from reaching the target.

### What if the test recordings help set the input scale?

In a separate pair of tests, we changed which recordings set the minimum and maximum used to rescale the model’s inputs. One version used the training examples. The other also used the 160 examples reserved for judging command predictions. Each model group reached the simulated target **298 times out of 800**. Twenty-five misses became hits and 25 hits became misses. The approximate 95% interval for the difference was −3.25 to +3.38 points. Neither version saw the simulation layouts in advance.

The [saved results](results/summary.json) cover all six groups and 4,800 trials. The [second pushing task](../engines/README.md#selecting-the-top-quarter-on-a-second-task) uses different demonstrations and a different controller. Neither study establishes that filtering helps with lifting or real hardware.

## Repeating the experiment

A small neural network imitates how a simulated arm pushes a cube. There are six versions of the same training procedure per seed. We measured how often the cube reached the target after a move, and separately whether it was still there at the end. The earlier study is [here](https://github.com/H-Brian/nightbench/tree/e9ee18294edb78bfd59f3c957f37195f45121133/studies/xarm-push). The current follow-up uses the same collection, camera tracker and simulator family, new training draws and new test layouts.

## Recount without training

Run `python analyze.py` in this directory with Python 3.12 and NumPy 2.3.5. The program verifies all saved trials, the matched layout grid, cohort sizes, equal order blocks and summary statistics. Read results/summary.json for the bootstrap intervals, per-seed breakdown, initial exceptions and tracker misses. results/trials.csv gives per-run distances in meters. results/fits.json holds training IDs, scale parameters and held-out error per fit. For a seed, the offline holdout is the complement of the 640 IDs under all, using IDs 0–799. Recounting checks the supplied trial distances. To establish the distances independently, rerun the simulator from scratch.

## Recreate from the public data

In a separate working copy with a fresh Python 3.12 virtual environment, Linux with Mesa/EGL and standard graphics libraries, run the following. The last command rewrites the results of that copy. Lower JOBS to save memory. Source availability and simulator builds may change. No GPU or account is required for our pinned files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl JOBS=4
python -m pip install -r requirements.txt
python prepare.py
python experiment.py
python analyze.py --collect
```

prepare.py checks the hashes in manifest.json. The current Push and Lift files in that manifest have identical digests, so there is only one training source. An older Push revision is checked for repeated rows. The duplicate weighting is excluded from every training arm in this follow-up. Each source trajectory contains 25 frames. We read 800 distinct state/action histories and track cube and target positions from color masks. The tracker fell back to a prior cube position in 832 of 20,000 source images. A missed initial cube detection uses a fixed default. The target is located once per recording when possible. quick.py simplifies the rendered arm surfaces for speed. The physics model is separate from those rendering changes.

For each seed we randomly set aside 160 recordings. The four selection models learn from all 640 eligible clips, 160 with highest total recorded reward, 160 drawn at random or 160 random clips matched to the reward group's counts per block of 100 IDs. Controls can contain some selected clips. Later recordings tend to have better scores. Ordered blocks address part of this confound. A high total reward also reflects starting conditions and command costs.

Two additional models use all 640 and transform 15 visual, state and time inputs to training-range units of −1 to 1, without clipping. Only the second uses all 800 to estimate the input scale. We leave the three command outputs in the original units. The same training draws and weight initialization are used in each scaling pair. This can affect the optimization path. The separately generated simulator starts remain unseen by both models. These two fits are a separate comparison from the raw-feature models.

Each network has three hidden layers with 96 ReLU units each. Each sees 2,000 Adam updates of 128 sampled frames. A smaller training set is sampled more often. The offline error compares clipped actions to commands in the unused recordings. Each policy then controls a simulated xArm with a new frame after every command. A hit means the cube center is within 5 cm of the target in 3D at one or more of the 25 post-command observations. An exploratory omission of already-close starts is reported alongside the full analysis.

The 95% intervals are approximate percentile ranges from independently resampling the ten model seeds and 80 layouts with replacement. Each of 20,000 draws reuses the same indices across both models. This describes variation over these training draws and starts, conditional on one finite dataset. It cannot measure new data sources, tasks or hardware. Design and a launch correction are in DESIGN.md. The FOWM, SimXarm and Nightbench license texts are included.
