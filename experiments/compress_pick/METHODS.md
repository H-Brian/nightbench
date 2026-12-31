# How to repeat the comparison

Use Python 3.12.16 on Linux, from this directory in a Nightbench checkout. See [initial plan](PLAN.md). Run python report.py with NumPy 2.3.5 to recount the three saved CSVs. The first 13 rows of summary.txt give pickup method, retained commands, successes, gains, losses, percentage-point change, and 95% interval. The next six do the same for a follow-up. Wrist rows show method, percent retained, normalized error, jaw error in recorded units, normalized error difference, and interval. Resample matched starts or episodes with replacement 10,000 times. Intervals condition on a fitted model and one source, without multiplicity adjustment. They exclude training uncertainty and possible session dependence.

For a fresh run install the [simulation requirements](../pickup_handoffs/requirements.txt) plus av==15.1.0, pyarrow==27.0.0, and scikit-learn==1.8.0. Use curl for the pinned camera downloads. Commands overwrite result CSVs.

```sh
python lift.py
python repeat.py
python fetch.py
python wrist.py
python report.py
```

## Pickup

We reuse the [SO-101 Nexus model and pinned source](../pickup_handoffs/SOURCES.md) and the bench.py controller. The simulated arm receives the true initial cube position and executes a plan without further camera feedback. Each of 50 source runs contained a closing event. The full command sequence is used to align that event at index 150 before compression. The controller interpolates retained commands linearly and uses local quadratic regression across demonstrations to predict the trajectory for a new position. All methods use identical playback rates and a 15-step final hold. Both fingers must exert opposing contact forces and lift height must exceed 5 cm on all last ten steps.

Uniform and random retain endpoints. The event control fixes indices 0, 149, 150, and 210 and repeatedly divides the longest remaining interval. All three validation bandwidths yielded 23/24, so the planned tie-break kept 0.047. After inspecting initial results we tested 11 commands again on 96 fresh starts, seeds 960000–960095, with three new random selections on those same starts. No independent training archive was used. This is storage thinning after preprocessing. It requires the original trajectory for alignment and reconstructs dense commands before execution.

## Wrist camera

[TakuyaHiraoka’s SO-101 data](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85) uses the [existing hash manifest](../review_timing/pens-source.json). Check all 36 files, episode frame indices, video presentation times, offsets, and decoded lengths. Exclude interventions and other tasks. These are policy attempts, including failures. Test episodes follow training and validation episodes within the same collection. This does not establish independence across camera setups.

An ensemble of 48 randomized trees predicts six commanded joint changes from current joint readings and 8 × 8 RGB wrist images. Minimum leaf size 5 won on validation. Predict each frame separately. The main score averages absolute errors divided by each joint's training change standard deviation, then averages equally over episodes. All variants share full-training normalization and tuned settings. Only the fitted pairs are thinned. Uniform keeps endpoints, random draws without replacement. The full state-only and no-change controls scored 0.6498 and 0.7944. No model was deployed. Compression of file sizes, speed, and physical success remain unmeasured.
