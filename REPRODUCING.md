# What each Nightbench check repeats

**ACT sampling.** Run `python report.py` with NumPy and `python count_windows.py` in [act_budget](experiments/act_budget/) to check published scores and command coverage.

**Training frame budgets.** Run `python report.py` and `python report.py --repeat` in [demo_budget](experiments/demo_budget/) with NumPy to recount the saved trials.

**Video timing and sampling.** Recount [sample choices](experiments/frame_budget/) with Python alone or regenerate them using the same physics environment as the [timing baseline](experiments/event_timing/).

**Matched bin drops.** Run `python check.py` in [experiments/bin_checks](experiments/bin_checks/) to recount the saved rows. Use a separate Python 3.11 environment for the full physics run.

Run these commands from the repository root in a fresh Python 3.12 environment. They use a CPU. Use a normal Python interpreter with assertions enabled. The shell examples use Bash.

**Success detector simulations.** In experiments/success_judge, install the separate requirements, run `python physics.py`, then `python verify.py`. This regenerates 2,000 scripted examples and 1,000 drops on CPU. [Study and code](experiments/success_judge/)

## Check concept tags against recorded outcomes

```sh
(cd experiments/concept_tags/vision && python offline_check.py && python -m unittest test_recount)
```

This needs only the standard library. It recounts the 44 held-out pen attempts and checks which pictures shared tags. [Run the image models](experiments/concept_tags/vision/REPRODUCE.md) or [repeat the separate text checks](experiments/concept_tags/#reproduce-the-text-checks) for fresh predictions.

## Check simulated pickups after a change of control

Run from a separate Python 3.12 environment. Recount the main comparison and two extensions from the saved results with NumPy alone.

```sh
python -m pip install numpy==2.3.5
(
  set -e
  cd experiments/pickup_handoffs
  python verify.py
  python recount_extra.py | cmp - extra-summary.json
  python recount_fresh.py | cmp - fresh-summary.json
)
```

[Repeat the MuJoCo runs from the pinned source](experiments/pickup_handoffs/#reproduction) to test the physics again.

## Check human corrections in training examples

```sh
(cd experiments/training_targets && python verify.py)
```

This checks saved counts and model comparisons. [Run the read-only checker or repeat CPU training from pinned inputs](experiments/training_targets/METHODS.md) in a separate environment with LeRobot 0.4.4.

## Compare the reviewed task stop with the last valid frame

```sh
(cd experiments/review_endpoints && python recount.py && python -m unittest -v)
```

This recounts saved gripper flags and AI votes. [Verify the flags from the original and exported recordings](experiments/review_endpoints/#reproduction-and-credit) with the pinned public inputs. That check does not rerun the AI.

## Check the last four seconds

```sh
(cd experiments/review_timing && python window_check.py && python -m unittest test_recount direction.test_results test_window)
```

This recounts saved decisions. [Run the original videos or the separate CPU image models](experiments/review_timing/REPRODUCE.md) to repeat inference.

## Verify Nightbench Inspect and the one-frame replay

```sh
python -m pip install '.[video]'
nightbench inspect --demo
python -m unittest discover -s tests -p 'test_inspect*.py'
python experiments/inspect_comparison/test_comparison.py
(cd experiments/camera_slots && python -m unittest test_lag)
```

These commands exercise the local checks and verify saved measurements. For fresh measurements follow the separate environment instructions for [eight numbered recordings and three tools](experiments/inspect_comparison/) and [20 predictions from a released model](experiments/camera_slots/LAG.md).

## Rerun the recording study from the pinned inputs

These commands fetch the original numeric data or metadata and check each input against a recorded digest. The mug experiment fits the predictors again. The survey reuses a fixed list of search results, so it cannot describe the current Hugging Face rankings. Allow about 750 MB of downloads in total.

```sh
python -m pip install . numpy==2.3.5 duckdb==2.0.1
work=$(mktemp -d)
python examples/verify_sorting.py
python examples/verify_continuity.py --controls > "$work/continuity.json"
python examples/verify_mug_error.py > "$work/mug.csv"
python examples/verify_survey.py > "$work/survey.json"
diff -u examples/continuity-results.json "$work/continuity.json"
diff -u examples/mug_error.csv "$work/mug.csv"
diff -u examples/survey-results.json "$work/survey.json"
```

The sorting check compares the inferred groups with the publisher’s map. The three diff commands compare newly computed outputs with the saved reports. For an offline survey, supply `--offline DIR` with a verified local copy of the [input manifest’s files](examples/survey.json) under `DIR/<tag>/<path>`. The verifier still checks the size and digest of every file.

The [continuity controls](examples/CONTINUITY.md) measure wrong joins when a neighbor is missing. The [prediction test](examples/MUG_ERROR.md) asks whether sibling clips reduce command error. The [survey](examples/SURVEY.md) counts detectable overlap. None measures how often builders trained on their own tests.

## Recheck three published artifacts from their original files

Use a fresh directory for each check so an old output cannot be mistaken for a newly generated one. The final comparisons should print nothing. Original data stays outside the repository.

```sh
src="$PWD/evidence/sources"
scratch=$(mktemp -d)
mkdir "$scratch/fastwam" "$scratch/libero" "$scratch/can"
cp "$src/fastwam.py" "$src/downloads.json" "$scratch/fastwam/"
cp "$src/libero.py" "$scratch/libero/"
cp "$src/can_pairs.py" "$scratch/can/"
(cd "$scratch/fastwam" && python -I fastwam.py --fetch)
(cd "$scratch/libero" && python -I libero.py --fetch)
python -m pip install h5py==3.14.0 numpy==2.3.5
curl -fLsS --retry 2 --max-filesize 50000000 \
  https://downloads.cs.stanford.edu/downloads/rt_benchmark/can/paired/low_dim_v141.hdf5 \
  -o "$scratch/can/paired.hdf5"
(cd "$scratch/can" && python -I can_pairs.py paired.hdf5 > can_pairs.json)
diff -u "$src/settings.json" "$scratch/fastwam/settings.json"
diff -u "$src/paired.json" "$scratch/libero/paired.json"
diff -u "$src/can_pairs.json" "$scratch/can/can_pairs.json"
```

| Record | What this runs | Limit |
| --- | --- | --- |
| NB-001 | Reads nine files across three FastWAM revisions and computes the scaling of three sample pixel values. | Does not load or evaluate the full policy. [LeRobot already documents the normalization issue](https://github.com/huggingface/lerobot/blob/main/docs/source/policy_fastwam_README.md). |
| NB-002 | Checks three files, including the authors’ original paired results. Of 50 starts, both versions succeeded on 33, only the earlier version on 14, only the later one on two, and neither on one. | This is a recount. A fresh simulation would need to execute the policy in both environments. [The authors already reported this result](https://github.com/huggingface/LIBERO/pull/6). |
| NB-010 | Reads all 200 original Stanford Can Paired demonstrations, compares initial states, and checks the supplied split. | The pairs are intentional. We inferred scene identifiers from adjacent IDs. The tolerance was chosen on this file. |

See the [original reports, pinned sources, and limits](evidence/sources/README.md). The first two checks credit their original reporters. The third illustrates why grouping by exact equality can miss related scenes.

## Check camera inputs

The [third-camera study](experiments/camera_slots/) covers matched simulation runs and replay on five recordings for a separate model. To verify the saved results without downloading either model, run `(cd experiments/camera_slots && python -m unittest discover -v && python recount.py)`.

## Check the saved outputs offline

With the dependencies above installed, these commands run the tests and check the saved evidence. The last two checks recalculate metrics from recorded outcomes. They do not refit the robot controllers or run the physics engines.

```sh
python -m unittest discover -s tests
python evidence/verify_all.py
(cd experiments/so101-next && python verify_tables.py)
```

[Back to Nightbench](README.md) · [Use the command-line tools](TOOLS.md)
