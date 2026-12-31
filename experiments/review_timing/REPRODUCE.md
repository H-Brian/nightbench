# Reproduce the study

Run from `experiments/review_timing`. Use a new copy to retain the saved comparison since running the scripts overwrites the derived files. The report and offline tests include no video, pretrained weights, or cached image embeddings. The scripts never send clips or instructions to a remote model.

## Check the included results offline

Only the Python 3.12 standard library is needed for these commands.

```sh
python -m unittest -v test_recount direction.test_results test_window
python recount.py
```

The first 14 tests check the split lists, recorded counts, score signs, combination workload, two known historical corrections, timing grid, matched pairs, small sample stress test, and direction controls. They recount the saved evidence. They cannot verify model inference or source labels independently. The additional window test checks the cheap two-endpoint rule and the reset breakdown.

## Rerun the bowl timing comparison by itself

Use Python 3.12 in a clean environment. This path downloads about 1.25 GB of public bowl data. It verifies the video files against the manifest and checks the annotated endpoints against the saved scores. The two-endpoint comparison is derived from the grid. No neural model is loaded on this path.

```sh
python -m pip install numpy==2.3.5 opencv-python-headless==4.13.0.92 av==15.1.0 pyarrow==22.0.0
python history.py
python timing.py
python window_check.py
python -m unittest -v test_window
```

## Run the full CPU experiment

The environment was Linux and Python 3.12.16. Use a fresh virtual environment with CPU builds. The requirements pin direct packages, not all transitive dependencies. Allow several GB for packages and local cache. The main public downloads total about 1.6 GB excluding Python packages. No account or token was needed for this run. If a file becomes unavailable or a digest changes, stop rather than silently changing the source.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu
python -m pip install -r requirements.txt

# Pinned public files and camera extraction
python encoders/weights.py
python direction/fetch.py
python bowls.py
python pens.py
python arm.py
python history.py

# Local inference and checks
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m encoders.smoke
python features.py
python compare.py
python extra.py
python timing.py
python -m direction.run
python -m direction.coverage
python recount.py
python -m unittest -v test_recount direction.test_results test_window
```

Leave Python assertions enabled. Files under cache are local downloads or intermediate data. The timing script checks the cached MP4 files and will retrieve any missing copies. The direction test sets its own CPU thread count. Rounding, decoder, or CPU differences can change scores near zero.

We ran the three encoders on the public inputs and verified the two encoder smoke tests. We repeated the pen and bowl endpoint inference and confirmed identical decision files. The cup endpoint inference also repeated byte for byte. The ArmNet encoder pass was run once. Its saved features were rescored. These are repeatability checks on the same recordings. OpenCV 4.12.0.88 was initially present with NumPy 2.3.5, outside its declared requirements. We ran the pen, bowl, and cup checks with the compatible 4.13.0.92 build pinned here. The 24×24 ArmNet pixel input was identical on both builds. ArmNet's neural encoders receive the same PyAV RGB frames, independent of OpenCV. We did not install this whole stack a second time from an empty machine.

For this release we decoded the seven bowl videos again on CPU. All 1,407 sampled margins matched. The timing output was byte-identical to the first run. That verifies repeatability on the same clips. The separate two-endpoint rule is a recount of the first and last margin in each saved window.

## Evidence map

- The three SO-101 data manifests are arm_source.json, bowls-source.json, and pens-source.json. The ArmNet file pins cover the metadata, published outcome listing, and 340 videos. The other manifests pin the selected data tables and camera files. See direction/sources.json for the second arm and encoders/sources.json for the weights. History checks the two earlier and one current release against results/history.json.
- All primary episodes and split IDs are in results/arm.json, bowls.json, and pens.json. Each held-out picture receives its own scores. Positive means closer to success, negative means closer to failure, zero is unresolved. Duration uses the difference in distances to per-outcome median frame counts. Unit-length image embeddings and normalized class averages give a cosine similarity margin. The pixel check treats a 24 by 24 RGB image as a vector. Change uses the difference of two unit vectors. All use the same splits. For bowls the three wording alternatives are listed in features.py. No optimization of model weights was performed.
- The color rule records visible blue and pink area relative to the start, blue displacement, and final distance to the original pink center in initial pink diameter units. It expects ratios above 0.5 for blue and below 0.4 for pink, blue displacement above 0.45, and target distance below 0.6. A zero score can indicate that a starting bowl was not located. These assumptions are specific to the camera and bowls.
- The agreement rule only votes when both methods have the same nonzero sign. Count unresolved clips separately. The budget test averages within-task ranks, not raw scores. For simple methods ties use a stable hash of the clip ID, and combined rankings average midranks first. The budget is one fifth of each task rounded up. Longest-first is an extra shortcut check. No human was timed.
- results/summary.json contains method totals, false alarms, missed failures, abstentions, equal-budget comparisons, task-level results, paired IDs, and recounts. Balanced accuracy averages the fraction of successes and failures correctly identified. Abstentions earn no credit. The matched pairs use absolute frame count difference divided by the larger count, smallest difference first without reuse. Small differences in pooled counts should not be read as independent statistical evidence.
- results/arm_saved.json stores derived binary decisions using the published 0.5 threshold. No remote model calls were made. The published 8B bowl score recount is separately reproducible in landscape.md.
- results/extra.json stores old-label queue order and the 100 draws per reference count. The original outcomes were reconstructed for the examples from the two verified changes. results/timing.json gives 21 color margins per clip over four seconds and totals. results/bowls_earlier.json and the two exclusion panels give the other controls. The pen reverse split and alternative frame choices reuse original data. See direction/ for its separate controls.
- PLAN.md records the main design and exploratory extensions. The main objective was to decide whether a combined check warranted inclusion in Inspect. It did not meet that bar.

All source media and models remain with their owners. Shisso Robotics / ravediamond supplied the bowl recordings and original correction (CC BY 4.0), TakuyaHiraoka the pen recordings (MIT), ArmNet the six-task comparison (Apache 2.0), RoboJev the evaluation listing and model reports, and RoboMeter the held-out USC Koch material. Links and revision details are in the manifests and reports. Consult each source for its own reuse terms.
