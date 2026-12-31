# Does a camera help reconnect robot demonstrations?

**Yes for this collection, with a cost.** In 150 test transitions, requiring agreement between motion and a MobileNetV2 image fingerprint reduced false links from 48 to 11 when the true next clip was missing. It accepted two fewer correct links when the answer existed. Use this to prioritize manual review. Keep automatic leakage flags disabled.

## Same rule for every method

Each row uses the same 150 queries twice, once with the answer available and once after removing it. A winner must have less than half the distance of the runner-up. The system can abstain.

| Signals | Ranked first correctly | Correct links accepted | Wrong links accepted with target present | False links with target removed |
|---|---:|---:|---:|---:|
| Final and initial joint state and command |149|146|0|48|
| Same motion + 16×16 color |150|144|0|24|
| Same motion + MobileNetV2 |150|144|0|11|

These are full-precision motion results. The 77% relative reduction applies to this particular cutoff. After separately calibrating each method the comparison was 16 versus 13 false links, with 140 versus 145 correct links. The apparent benefit depends strongly on the decision rule.

## Two-bit compressed motion

For each of five rotations from the [previous pilot](SO101.md), compare an eight-frame tail against every other clip's eight-frame head. Calibrate the ratio separately for each method. Choose the sixth smallest target-absent ratio on 100 calibration queries, accepting only ratios strictly below it, capped at one. This allows at most five false accepts in calibration. It offers no guarantee on new data.

| Signals | Ranked first correctly | Correct links accepted | False links with target removed |
|---|---:|---:|---:|
| Two-bit motion |82–101|2–9|3–6|
| Two-bit motion + color |147|128–132|5–10|
| Two-bit motion + MobileNetV2 |146–147|122–132|2–6|
| MobileNetV2 alone |145|127|5|

No calibrated row above accepted a wrong link with the answer present. The compressed combination makes far more usable matches than compressed motion alone. It does not consistently improve on vision alone. Color is a serious low-cost baseline. The two-bit representation only applies to motion. We scored the full gallery and did not benchmark a compact combined index.

## Evidence and limits

- The [mug cut map](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1) provides 50 source recordings with six clips each. Use the first 20 parent IDs for calibration and remaining 30 for evaluation, five transitions per parent. The gallery is shared, with each query clip excluded. Results are exploratory, including prior inspection of motion on these clips. The 150 transitions are correlated within 30 recordings.
- In addition to deleting just the successor we removed every candidate from the query parent. The fixed endpoint and endpoint + AI rules again gave 48 and 11 false links. See [all counts](vision.csv). These are forced missing-answer tests, not deployment error rates.
- Verify the 50 repeated motion rows, then compare the last pre-padding frame to each first frame using front-stream metadata at 30 fps. Check durations and total decoded count. No independent confirmation of optical sync. No wrist view or second scene was tested. Some cuts overlap and some have gaps.
- Use 224-square RGB frames, then either mean pool into 16-square thumbnails or use 1,000 MobileNetV2 output logits with ImageNet normalization. Combine cosine distances by geometric mean after flooring each at 1e-10. No learned fusion weights. Model pretraining overlap is unknown. These tests concern immediate successors, not proof of shared provenance or robot success.

## Reproduce

Run in experiments/motion_index with Python 3.12, NumPy 2.3.5, PyArrow 25.0.1, ONNX Runtime 1.32.0, and FFmpeg with AV1 decoding. The script checks input digests, downloads missing motion and map files via real.py, and writes a local feature cache. The initial decode and inference took about 77 seconds on CPU. We reran scoring on the cached features and reproduced the counts. Do not commit downloaded data, weights, or feature caches.

```sh
base=https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/resolve/85a53d6d7f224e083d889e0bd45718c952f95ac1
curl -fL "$base/videos/observation.images.front/chunk-000/file-000.mp4" -o front.mp4
curl -fL "$base/meta/episodes/chunk-000/file-000.parquet" -o ep.parquet
curl -fL https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx -o net.onnx
OPENBLAS_NUM_THREADS=1 python vision.py > run.csv
diff vision.csv run.csv
```

[Model source](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet). Floating point differences can affect thresholds. Next freeze the calibration and test a different room and camera with known missing parents.
