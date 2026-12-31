# Does ACT need every starting image?

**Try fewer optimizer updates first.** Four passes through every fourth starting image cut training time by 71% versus four full passes. A single pass through all starts finished even faster here. A smaller training array helped memory, but dropping starts alone did little for time at a fixed update count.

We trained a compact LeRobot Action Chunking Transformer on 48 SO-101 pen attempts and tested it on 28 other recordings. Each start combines an 8 × 8 wrist thumbnail with joint readings and predicts ten consecutive commands. We keep original command timing, even when we skip starting images. This is an offline imitation test with autonomous successes and failures, not physical pickup success.

| Training schedule | Updates | Median CPU training time | Peak process MiB, median | Chunk error ↓ | Jaw error ↓ |
|---|---:|---:|---:|---:|---:|
| All starts, four passes |640|12.52 s|295.89|0.6125|2.748|
| Every fourth, four passes |160|3.67 s|279.92|0.5972|2.683|
| Every fourth, rotating offsets |160|2.55 s|280.35|0.5997|2.628|
| Every fourth, continued |640|12.31 s|280.29|0.6168|2.737|
| All starts, one pass |160|2.77 s|295.45|0.6040|2.656|
| All starts, four passes, no visual information |640|14.28 s|295.71|0.6177|2.838|

**What survived?** Every fourth start retained 5,110 of 20,373 training examples. Overlap kept 20,728 of 20,805 distinct command positions in at least one sequence. We never deleted footage. The float32 example array shrank from 20.1 to 5.0 MiB. Peak process memory fell only 5.4%. Decoding all recordings took another 28 seconds once, outside the training timer.

**How strong is the result?** At 160 updates every fourth start reduced average normalized error by 1.1% compared with one full pass, winning two of three seeds. Jaw error went the other way. Timing varied across runs, and the no-image comparison showed only a small average vision benefit. Do not assume this transfers to full-resolution ACT, GPU training, or another task. The four-pass comparison met the pilot criterion, but the short control weakens the case for a standalone compression product.

[Open the interactive calculator on Rumi Robotics](https://rumirobotics.com/training-budget/) or download [calculator.html](calculator.html) and open it locally. It works offline.

## Check your own window lengths

For episodes with 120 and 205 frames, run this read-only example. It prints zero-based local start indices and counts commands left out. No robot or dataset is needed. Do not use indices across episode boundaries. It assumes complete, unpadded chunks and consecutive frames.

```sh
python mask.py 120 205 --horizon 10 --stride 4
python -m unittest test_mask
```

[Plan](PLAN.md) · [Methods and prior work](METHODS.md) · [Scores](summary.txt) · [Earlier single-command study](../compress_pick/)
