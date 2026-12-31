# Does sharing a recording make a test easier?

We tried two simple predictors on [300 clips from 50 recordings](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1). Each predictor saw the **same test frames twice**. In one case its training data included other clips from the same recording. In the other the whole recording was new to it. We used the publisher’s recording IDs to run this experiment.

**Neither predictor benefited consistently across the full test.** Lower mean absolute error (MAE) means the prediction is closer to the recorded command. The last two columns give the average percentage reduction with sibling clips and the range over three random pairings. A negative value means the error increased.

| Predictor | With siblings | Unseen recording | Mean reduction | Range |
|---|---:|---:|---:|---:|
| Linear ridge regression | 1.5629 | 1.5612 | −0.11% | −0.96% to +0.60% |
| One nearest neighbor | 1.4456 | 1.4743 | +1.93% | −0.83% to +3.80% |

The location of the frame was worth a closer look. Within 30 frames of either end of a clip, the nearest-neighbor predictor had **18.62% lower error** with siblings across 12,297 rows. On the 22,211 interior rows, its error was **5.28% higher**. Short subtasks like grasping and releasing have no interior rows. This exploratory breakdown mixes task differences and distance to the cut.

These are predictions of logged commands from joint readings. A robot’s success rate, a camera-based policy’s performance, and the accuracy of inferred recording groups are separate questions.

## Reproduce

After installing Nightbench from the repository root, run the following command. It downloads two pinned files totaling about 2.3 MB and prints [the per-seed results](mug_error.csv).

```sh
python examples/verify_mug_error.py
```

1. Start with 50,299 frame rows. Remove 15,000 appended holds, both copies of 250 shared source frames, and 291 remaining rows whose exact joint readings occur in multiple clips. This leaves 34,508 rows across all 300 clips.
2. Randomly pair the 50 recordings. For each pair, hold out the same subtask from both recordings and rotate through all six subtasks. Train one model per side on 25 recordings, using the same row counts per pair and subtask. Training sizes vary from 12,258 to 12,819 rows per model across rounds. Each retained row is scored once per condition in each repetition.
3. Standardize the six joint readings using each training set. Predict the difference between the command and the readings at the same frame. The linear fit uses a ridge penalty of 100. The nearest-neighbor fit copies the difference at the closest training state by Euclidean distance. Neither model sees task names, images, or source IDs.
4. Average absolute error over the six native command channels and all scored frames. Calculate `100 × (1 − sibling MAE / unseen MAE)` for each seed, then average. The three seeds reuse recordings. The ranges show sensitivity to pairing and do not give confidence intervals. Both the presence of siblings and the other training recordings change between models.
