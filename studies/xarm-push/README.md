# What happens when an arm sees every training example twice?

A public collection of xArm examples appeared under two task names. [Nightbench Mix](../../MIX.md) found 800 distinct movements in 1,600 entries and flagged the different instructions. We wanted to know whether that changes what the arm can do.

**We found a difference of just one hit in 800 trials when we doubled every example.** With a fixed training budget, each movement still had the same chance of being sampled. Some outcomes changed in each direction. The model trained with two copies gained 67 hits and lost 66. The approximate 95% interval for the overall change ran from −5.9 to +6.5 percentage points, so a moderate effect in either direction remains possible.

## What counted as a hit?

The simulated arm had 25 moves to push a cube to a target. A hit meant the cube center came within 5 cm of the target after any move. We also checked the last move separately. Each row covers eight training runs on the same 100 new layouts. All models got the same number of training updates.

| Training examples | Reached target | In range at the end |
|---|---:|---:|
| All 640 once | 337/800 (42.1%) | 329/800 |
| All 640 twice | 338/800 (42.3%) | 330/800 |
| Extra copies as in the older export | 393/800 (49.1%) | 380/800 |
| Random 160 | 271/800 (33.9%) | 223/800 |
| Last 160 by episode ID | 454/800 (56.8%) | 434/800 |
| Random 160 matched by recording order | 476/800 (59.5%) | 433/800 |
| Highest-scoring 160 | **531/800 (66.4%)** | **511/800** |

## Which attempts should you keep?

The original agent was learning while these attempts were recorded. A model can get better at imitating its mistakes. The model trained on the highest-scoring quarter made **larger** errors predicting recorded commands than the one trained on everything, yet reached the target more often in simulation.

There is a catch. **95.1% of the examples selected by score came from the second half of the collection**, averaged across fits. The top quarter may benefit simply from containing more attempts made later in training.

To test that explanation we ran 1,600 additional trials on the same layouts. First we used the 160 highest episode IDs in each training pool. Then we divided the collection into eight consecutive blocks and picked random examples from each block in the same proportions as the top quarter. Both groups outperformed a uniformly random quarter.

The advantage of selecting by score shrank from 32.5 percentage points over a random quarter to **6.9 points over the order-matched group**. The approximate 95% interval for the latter difference runs from +0.1 to +13.6 points. The score rule won six fits, tied one, and lost one. We chose the controls after seeing the initial results, and episode order is only a proxy for time. Another task with fresh layouts would be a stronger test.

The uneven-copy example comes from an older export where reading every file gave later attempts extra weight. The estimated change was +7 percentage points, with an interval from 0 to +14. We would not use this as evidence that adding duplicates generally improves performance.

## What about copies in a test?

In a separate experiment we kept the models fixed and let 132 of 160 exam recordings also appear in training. The reported movement prediction error fell by 2.8% on average. A model can look better just because the exam changed. Keep repeated recordings together when splitting your data.

## Reproduce or challenge the result

- Run `python studies/xarm-push/check_results.py` from the repository root to recount hits from [the saved outcomes](results/outcomes.csv) without installing anything.
- See the [methods and full training instructions](METHODS.md) for the pinned inputs, comparisons, and uncertainty estimates. The [summary](results/summary.json) contains the results broken down by training run.
- This is an exploratory study of one small camera-assisted model design on one simulated pushing task. A single copying score can miss important differences in task success. We have no physical robot results here.

A useful independent replication would keep these selection rules fixed and try another task on fresh layouts. Reports with no improvement are welcome.
