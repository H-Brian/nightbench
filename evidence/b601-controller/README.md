# NB-017 · Should the B601 change how it supports a load during travel?

December 29, 2026 · H-Brian · MuJoCo simulation

**Keep full gravity compensation as the default in this simulation.** Increasing support late in the move reduced sideways drift in all 36 lifts and 23 of 36 lowerings. When the arm was told the load weighed 20% less than it did, the median lowering drift rose slightly, by 0.008 mm. The [test plan](https://github.com/H-Brian/rumi-research/blob/5365150dc86fc6199920b98601ada54d16d15625/studies/b601-controller/WEIGHT_PLAN.md) required a median reduction of at least 20% in every group.

## Moving a fixed load

The simulated B601-RS moved 160 mm vertically with 50, 100, or 150 g attached. Both controllers used the same classical correction and weight estimate. The control compensated for the full estimated weight throughout. The alternative started at half and increased smoothly to full between 70% and 90% of the commanded move.

| Weight estimate | Lifts with less drift | Median reduction lifting | Lowerings with less drift | Median reduction lowering |
| --- | ---: | ---: | ---: | ---: |
| 20% low | 12/12 | 23.3% | 5/12 | −1.4% |
| Correct | 12/12 | 30.4% | 8/12 | 27.3% |
| 20% high | 12/12 | 33.7% | 10/12 | 41.7% |

Each comparison paired two runs at the same offset, load, direction, and weight estimate. We measured the 95th percentile of sideways distance over the middle 80% of actual travel, then took the median percentage reduction across pairs. All 144 runs held within 2 mm and 1° for three seconds. Each method passed the tighter 1 mm check on the same 64 of 72 cases.

## Separate square test

Across [96 square runs](https://github.com/H-Brian/rumi-research/blob/5365150dc86fc6199920b98601ada54d16d15625/studies/b601-controller/test.csv), both tuned damped least squares (DLS) and the learned PPO correction finished 16/16 squares at each corner tolerance. With correction disabled the arm finished 9/16 at 1 mm and 12/16 at 2 mm. Finishing a square says little about drift between corners. Only DLS was used in the paired vertical test.

The controller and simulator shared a model family. The arm never grasped an object. No physical robot was tested. A next check would repeat lifts alone on a different arm model using the same schedule and full compensation as the control.

[Read the brief](https://rumirobotics.com/research/briefs/b601-controller/) · [Study and reproduction files](https://github.com/H-Brian/rumi-research/tree/5365150dc86fc6199920b98601ada54d16d15625/studies/b601-controller) · [Local counts and source hashes](summary.json)

To recount the vertical results, save [weights.csv](https://github.com/H-Brian/rumi-research/blob/5365150dc86fc6199920b98601ada54d16d15625/studies/b601-controller/weights.csv) and [recount.py](https://github.com/H-Brian/rumi-research/blob/5365150dc86fc6199920b98601ada54d16d15625/studies/b601-controller/recount.py) together and run `python recount.py` with Python 3.11 or newer. This checks the saved runs on a CPU without rerunning the simulator.
