# Repeat the camera check

The quick check needs Python 3.12 and the standard library. Run it inside this folder. It recalculates classification summaries, ranking scores, pen-tag counts on held-out attempts, and identical-code counts at both image budgets from saved outputs. It does not download files or run a model.

```sh
python offline_check.py
python -m unittest -v test_recount.py
```

## Fresh CPU run

First run the parent experiment’s `download.py` from the parent directory. Use its pinned [UCE-Gemma snapshot](https://huggingface.co/klpeng/uce-gemma/tree/250b1e7efac4fc1ff47532fa998bb753738daa73) and place it in `../model/`, including the Python files and the complete `gemma_embedder/` directory. Check the parent hash manifest before importing model code. Add the CPU build of torchvision matching torch and the dependencies in `requirements-vision.txt`. Our environment used Python 3.12.16, torch 2.8.0+cpu, torchvision 0.23.0+cpu, and PyAV 15.1 with AV1 support. Run without Python optimization flags so assertions are active. All model inference uses local files.

```sh
python -m pip install -r ../requirements.txt -r requirements-vision.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python prepare_recordings.py
# Inspect the four pinned files before running the extractor.
python bowlsprep/pens.py
python prepare_vision.py
python -m unittest -v test_vision.py
python visual_embeddings.py --anchors end start --threads 1
python visual_embeddings.py --anchors toy_end toy_start --threads 2
python score_images.py --out recomputed.json
python -c "import json, offline_check as c; c.recount(json.load(open('recomputed.json')))"
python sensitivity.py --source recomputed.json
```

Only the two input preparation scripts and `bowlsprep/pens.py` need public HTTP. Do not include downloads or cached features in a release. Use the same batch size, processor, token budget, and dtype when comparing the saved results. Hardware and library versions can change BF16 outputs. The archive contains derived metrics and per-attempt comparison scores. The original recordings, model parameters, and embeddings are omitted.

## Source and implementation details

- [Nightbench extraction and comparison](https://github.com/H-Brian/nightbench/tree/4225bf1358864654d0faaec01ade7996a29f1522/experiments/review_timing). Four files are fetched with SHA-256 checks. The inherited `bowls.py` provides decoder utilities. Only the pen dataset is downloaded. The processor checks the file digests, episode row alignment, 30 Hz timestamps, task and intervention fields, and terminal reward structure.
- [TakuyaHiraoka's SO-101 recordings](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85). The extractor checks 46,016 rows across 101 attempts. Keep 88 autonomous pen attempts and reserve eight toy attempts for a separate exploratory comparison. Omit five pen attempts with interventions. The measured outcome is the published binary terminal reward. We do not independently establish grasp success.
- [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b), the embedding revision specified in UCE's config. `prepare_vision.py` uses HTTP range requests for the visual tensors, totaling 335,515,648 bytes, and reuses the language weights in the UCE package. It verifies the layouts and reconstructed text-plus-vision SHA-256 before use. The audio tower is unused. Processor metadata comes from Google and the tokenizer files are from UCE.
- Each 384×288 wrist image is processed alone, batched as four single-image inputs. Passing a flat image list would join views into one input. The script verifies one output per image. We used no text prompt, Google's small 70-soft-token budget, 67 actual sequence positions, BF16 inference, FP32 attention-masked mean pooling, and L2 normalization. The result is a 768-number vector. This is a low-budget setting. The default image budget is 280.
- [UCE-Gemma head](https://huggingface.co/klpeng/uce-gemma/blob/250b1e7efac4fc1ff47532fa998bb753738daa73/_model.py) maps the same vector to the 128 highest-scoring concepts. Continuous values are sigmoid scores. The binary default keeps scores strictly above 0.92278. Missing entries count as zero. The scorer compresses unused columns without changing distances and keeps the head at FP32. The released fidelity scores cover text. This camera check is exploratory.
- Each method uses its own success and failure reference centroids. Scores above zero mean closer to success than failure. Zero counts as an abstention and a miss in the accuracy denominator. Pairwise AUC averages 483 success-failure comparisons with half credit for ties. These pairs share images and give no additional independent trials.

## Targeted follow-up

After observing the outcomes, we identified identical on/off ID sets covering successes and failures among the 44 held-out final images. For each set, any deterministic classifier restricted to just these IDs must choose a single outcome. Summing the smaller class count in every set gives a descriptive lower bound on errors. The script recomputes the 12 images in mixed groups at the default 280-soft-token budget (270 actual sequence positions, three CPU threads). It checks that the original selection is unchanged before running. This is an outcome-selected sensitivity test, so there is no full-budget accuracy estimate. The final command writes `sensitivity.json` in the working directory. Preserve the original result separately when comparing platforms.
