# Can a video reveal a reversed cup instruction?

A guess based on the opening picture alone picked the requested direction on eight of ten successful recordings and skipped two. It saw no movement. For a builder, that is a warning about shortcuts. A check can score well simply because people start the cup on the side opposite the requested destination.

## What we ran

Fresh local CPU inference on public recordings of a physical USC Koch arm. The lab ran no hardware. We took every original [USC Koch clip](https://huggingface.co/datasets/robometer/rbm-1m-ood/tree/3f3ee69ecc0ee0db627684da7d599ec26d08175c/usc_koch) for moving the orange cup from left to right or right to left. Each direction had five successes, five failures, and five suboptimal attempts. The twenty successes and failures matched the IDs, tasks, and labels listed in [RoboJev](https://huggingface.co/datasets/josefchen/RoboJev-evals/blob/5605d71129e4407c85381d2cefbc3c71ed8eeb71/benchmark.jsonl), a second listing of the same examples. We excluded paired and aggregate copies. All 30 files and their decoded video sequences were distinct.

For each success, we tested its published instruction and the opposite instruction against the same clip. A rule that picks the true direction detects the artificial reversal. A wrong prediction falsely challenges the original. Skipping a clip detects neither. These are ten paired tests. We did not find or count naturally incorrect labels. See the [plan](PLAN.md) for the thresholds set before watching or scoring the clips.

| Method | Flips detected out of 10 | False flags out of 10 originals | Successes skipped | Agreed with intent on 10 failures | Agreed with intent on 10 suboptimal attempts |
|---|---:|---:|---:|---:|---:|
| Opening picture shortcut | 8 | 0 | 2 | 5 | 10 |
| Orange region movement | 2 | 0 | 8 | 3 | 5 |
| TinyCLIP on final picture with both instructions | 5 | 5 | 0 | 2 | 6 |
| TinyCLIP change in preference for right vs left cup position | 1 | 0 | 9 | 2 | 0 |
| Movement and preference change must agree | 0 | 0 | 10 | 1 | 0 |

The orange rule used the center of the largest connected patch of orange pixels. In eight successes, including all five rightward ones, that patch in the last frame was below the minimum size. TinyCLIP favored the leftward instruction in every successful final image. Its standard center crop can hide edge details. The color method used the entire image. We cannot attribute the difference to the models alone.

The sole agreement between movement and preference change across all 30 clips came on a published **failure**, video 6. The orange region shifted left by 34% of the image width, consistent with the requested direction. Movement in the intended direction can still fall short of completing the task. Color can also pick up the wrong object. Keep these as counterexamples for evaluation. Avoid using these checks to accept, discard, or relabel demonstrations. One setup with two instructions does not establish performance on other cameras, objects, or arms.

## Reproduce or recount

Run from the folder containing direction and encoders. The first two commands download and verify the pinned inputs. The inference command decodes every clip and embeds its endpoints, overwriting the derived JSON files. The last command independently checks the saved decisions and totals using the Python standard library. A second full run on the same CPU reproduced the per-clip file byte for byte.

```sh
python encoders/weights.py
python direction/fetch.py
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m direction.run
python direction/test_results.py
```

See [encoder versions and weights](../encoders/README.md) and [input pins](sources.json). Additional versions observed on Linux CPU with Python 3.12 were PyAV 15.1.0, PyArrow 22.0.0, OpenCV 4.12.0, and NumPy 2.3.5. We also repeated the main direction test successfully with OpenCV 4.13.0.92 as pinned in the parent requirements.

In [scores.json](scores.json), +1 means right, −1 left, and 0 skipped. Horizontal positions are fractions of frame width. Area is a fraction of all pixels. The TinyCLIP fields are differences of cosine similarities. The [totals](results.json) count agreement with the published instruction separately within each outcome.

### Follow-up on the same recordings

In a follow-up we measured the median orange position in the first and last quarters of each video. We required at least three detections and at least 25% frame coverage per quarter. The movement rule then agreed on 5 of 10 successes, skipped 5, and disagreed on none. It also agreed with the requested direction on 3 failures and 6 suboptimal attempts. The same rule declined to judge all 30 clips when we replaced every frame with copies of the opening image. The opening-only guess still matched eight successful clips in that no-motion control. Run `python -m direction.coverage` after downloading the clips. Derived counts and decisions are in [coverage.json](coverage.json).
