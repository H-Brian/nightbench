# Did the robot pick up the pen?

[Nightbench](../../README.md) · Rumi Robotics · 22 December 2026 · Recorded SO-101 wrist views

An arm holds a red pen upright in attempt 80. In attempt 97, the fingers are open and the pen lies outside them. **Both pictures got the same four tags.** Two describe red, one describes a pen, and one describes tools. The recorder marked one attempt successful and the other a failure.

Use tags to help find clips. Keep the picture, its timing, and the recorded outcome when you decide which demonstrations to learn from.

[Image results and limits](vision/) · [Compare the examples](https://rumirobotics.com/concepts/) · [Written explanations](#sorting-existing-descriptions) · [Repeat the image test](vision/REPRODUCE.md)

## One scene, four ways to represent an image

We used 44 public pen pickups to show each method what a success and a failure looked like. On the next 44 we asked which group the last wrist picture resembled more. Each method used the same simple rule. The picture representation changed. We compared the answers with the published rewards.

| What the classifier used | Correct out of 44 | Failures called successes out of 23 | Successes missed out of 21 | Correct from the opening picture alone |
| --- | ---: | ---: | ---: | ---: |
| 24 × 24 color thumbnail | 42 | 0 | 2 | 18 |
| Google EmbeddingGemma 2 image vector | 41 | 0 | 3 | 23 |
| 128 strongest UCE-Gemma concept scores | 37 | 3 | 4 | 25 |
| UCE-Gemma on/off tags | 30 | 10 | 4 | 28 |

The tags got only two more answers right at the end than at the start. Starting conditions may give clues to the outcome. The sample is small. The single correct answer separating thumbnails from Google’s image vectors tells us little about performance elsewhere.

**How much detail did we keep?** We used the smaller 70-token image setting, which limits how much visual information the encoder processes. Two sets of tags each appeared on successes and failures across 12 attempts. Any rule forced to pick one outcome per tag set would miss at least four attempts, even knowing the answers in advance. We tried the default 280-token setting on just those 12 images. Only attempts 80 and 97 still shared tags across opposite outcomes. This follow-up cannot estimate accuracy at 280 tokens on the full test. Both settings used the same resized pictures.

**Scope.** These are fresh CPU runs on [existing recordings](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85) from [our timing study](../review_timing/). The test files are separate, but may share a setup or session. One file contributed 20 test attempts. This scene was already known to be easy for a color comparison. We did not train a robot, run hardware, or simulate new trials. No single method should be trusted to award success in another scene without testing it there.

We combined the released [UCE-Gemma](https://huggingface.co/klpeng/uce-gemma/tree/250b1e7efac4fc1ff47532fa998bb753738daa73) concept model with the corresponding [Google image encoder](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b). Published concept fidelity covers text. The camera test is exploratory.

### Check the saved results in seconds

From this folder, use Python 3.12 with assertions enabled. This checks the arithmetic without downloading media or running a model.

```sh
(cd vision && python offline_check.py && python -m unittest test_recount)
```

[See scores and tags per attempt](vision/image_results.json) · [Higher-detail recheck](vision/sensitivity.json) · [Fresh image inference](vision/REPRODUCE.md)

## Sorting existing descriptions

We hid literal category cues, taught a small classifier on other tasks, and checked the categories it assigned to each held-out task. Balanced accuracy gives each category equal weight. We also report the number right, which naturally gives common categories more weight. The rules were written for the vocabulary of each collection, after inspecting examples. No feedback from the test scores was used to change those rules.

| Test, direct cues hidden | Short word rules | Word model | Dense vectors | UCE tags | UCE scores |
|---|---:|---:|---:|---:|---:|
| 480 RoboFAC real reports, six tasks | 85.8% | 69.4% | 68.5% | 50.3% | 68.0% |
| 161 RoboFAC simulated reports, model fitted on real reports | 81.1% | 80.7% | 66.2% | 60.0% | 65.7% |
| 262 ViFailback reports, 21 task groups | 53.7% | 95.0% | 88.2% | 60.5% | 87.9% |
| 125 Guardian scripted captions, ten groups | 33.3% | 94.2% | 77.7% | 68.9% | 74.7% |

- The word model learned the importance of single words and adjacent pairs using TF-IDF. It got 425/480 correct in RoboFAC. All 55 misses were orientation errors, a category found in just two tasks. The short rules caught 53/60 such errors but only got 401/480 correct overall. On the 327 reports that never named a class exactly, the rules still scored 87.5% balanced accuracy and UCE tags scored 45.4%.
- We grouped paired cameras in [RoboFAC](ROBOFAC.md), removed repeated answers in [ViFailback](VIFAILBACK.md), and kept labels separate between collections. Both used machine-generated text informed by annotations. The authors describe the process in the [RoboFAC appendix](https://arxiv.org/html/2505.12224v4) and [ViFailback methods](https://arxiv.org/html/2512.02787v1). Hiding phrases leaves synonyms and writing patterns. These are neither blind diagnoses nor original user notes.
- [Guardian](https://huggingface.co/datasets/paulpacaud/rlbenchfail_test_dataset/tree/2a07643ffdcd9b6ac694f866fe6fb59814fca51b) is a shortcut check. 500 simulated failures yield 125 distinct before-and-after captions, 121 after editing. Eleven task variants form ten groups by prefix. A word model scores 100% on the raw templates. The training majority class changes across folds, so its pooled balanced score can fall below chance.
- The exploratory cue check in results/cues.json chooses the strongest single positive association on real reports, requiring at least ten occurrences and ten absences. On simulated reports the alignment tag found 28 relevant examples in 29 hits but missed 87 of 115. A tag about elbows linked to orientation problems on the real reports never appeared on the simulated ones. The text collision audit shows 89 of 480 edited notes share tag sets with differently categorized notes, versus only two of 262 on ViFailback. Tags may help explore material. Treating each set as a unique diagnosis would discard evidence.

## A small offline review queue

An exploratory alternative uses the word classifier's own uncertainty. Review the notes where the top two predictions are closest. On RoboFAC, inspecting the first 48 suggestions found 21 of the classifier's 55 mistakes. Random selection would average 5.5. Reviewing disagreements with UCE instead would average 9.4, breaking ties randomly. This exercise identifies **our classifier's mistakes**, with no evidence the underlying annotation was wrong. All 21 came from two tasks. On ViFailback a review of 40 notes captured 6/8 mistakes, with 1.09 expected at random. For the 161 simulated descriptions, a single review batch captured 12/23 mistakes in 17 selections versus 2.43 expected. The budget rounds 10% up within each group. The method is established uncertainty sampling. The comparison on this material is the contribution.

To try the local prototype, provide two JSON Lines files, one object per line. Each reference object needs text and label, with two or more labels across the file. Each new note needs a unique id and text. Use the same vocabulary and editing rules on both. The script prints identifiers, two guesses, and the score gap. Notes with no matching words come first and have no suggestion. It does not write to either input, call a model service, or change any label. A gap is a ranking signal, not a calibrated probability of a mistake.

```sh
python triage.py reference.jsonl incoming.jsonl --limit 10
```

## Reproduce the text checks

Use a fresh directory with Python 3.12 on Linux. Run from this directory except for the vision commands. Public inputs and model code download on demand. Do not turn off assertions. No raw notes, images, weights, or embeddings are included. The text model assets require about 768 MiB plus dependencies.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m unittest test_notes test_robofac
(cd vision && python offline_check.py)

# Fresh public annotations, then a three-way integrity check
python prepare_robofac.py --cache robofac_source --out raw/records.jsonl
python vifailback.py --out raw/vifailback.jsonl
python guardian.py --out raw/guardian.jsonl
python verify_inputs.py
python validate_queue.py
python audit_templates.py raw/vifailback.jsonl

# Check the 21 downloaded digests, then inspect model code before executing.
python download.py
python encode.py
python evaluate.py
python cues.py
python collisions.py
python review.py
python -m unittest test_notes test_robofac
```

The separate vision run also requires the verified model directory. Continue with [the separate vision recipe](vision/REPRODUCE.md). Follow the original publishers' terms. Input pins are in the scripts and hash manifests. Keep downloads local. The model weights, source annotations, and footage stay out of Git.

### Reading the evidence

- [PLAN.md](PLAN.md) and [vision/VISION_PLAN.md](vision/VISION_PLAN.md) record the local plans. Single-cue tests, tag conflicts, tag counts, the higher image budget, error prioritization are exploratory. No formal preregistration.
- The official CPU text package matched all 67 active concept IDs across five published examples with no extras. We embedded 928, 524, and 188 distinct input strings across the three raw and edited collections. The encoders are frozen. With the exception of fixed word rules, a majority vote, and shuffled-label control, each text representation uses L2-normalized rows and the same class-balanced logistic regression. Feature fitting and word vocabulary use training folds only. Numerical noise near a cutoff can affect membership.
- results/records.json, vifailback.json, and guardian.json contain pooled scores, correct counts, per-task breakdowns, class orders, and confusion matrices with true classes on rows. The optional top-five measure uses five slots per task per label, excludes tasks shorter than five, and includes absent labels with no correct hits. It uses random tie expectations. The shuffled baseline is one seeded check, not an interval. Both raw and edited variants are retained.
- results/review.json compares fixed budgets. results/queue.json checks the local prototype blindly against held-out references. results/collisions.json counts incompatible labels on exactly the same text concept sets. Recomputing reports overwrites local results, so keep the original zip for comparison.

Existing work includes concept extraction by [Kenny Peng and collaborators](https://kennypeng.me/uce), visual success classifiers in [LeRobot HIL-SERL](https://huggingface.co/docs/lerobot/hilserl), and uncertainty-based example selection in active learning. This pilot asks what evidence a builder loses when using those named tags in a narrow review workflow.
