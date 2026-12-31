# Which robot stream slipped?

**23 December 2026.** For a command offset relative to trusted joint feedback, start with those two signals. Adding front-camera motion and asking which stream changed introduced many false alarms. Keep these estimates experimental.

## Persistent shifts on real SO-101 logs

Use the [mug collection](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/tree/85a53d6d7f224e083d889e0bd45718c952f95ac1) from the [visual study](VISION.md). Estimate changes relative to the export's usual timing. An unchanged export may already contain physical lag. The [command fault pilot](../command_faults/) showed why the onset of an edit must stay outside the test.

Shift one motion trace at a time by ±3 or ±8 frames (100 or 267 ms at 30 Hz). Positive means delayed. No splices or wrapped edges enter the score. The same 76 clips appear under every condition. Each shifted row below pools four settings, so 304 trials do not represent independent recordings.

| Input changed | Exact stream and offset, all three signals | Within one frame |
|---|---:|---:|
| Joint feedback |171/304|233/304|
| Command |173/304|228/304|
| Camera |62/304|167/304|
| Unchanged |11/76|41/76|

When told the reference is joint feedback and only the command can move, pairwise correlation recovered 284/304 offsets exactly and 304/304 within one frame. It estimated zero on 71/76 unchanged clips. This easier task cannot distinguish a delayed joint stream from an advanced command stream. The camera and joint pair recovered only 73/304 camera offsets exactly.

**Exploratory follow-up.** Average candidate scores within six consecutive groups of five source recordings, assuming the same shift throughout each group. Three-stream search recovered 24/24 command, 24/24 joint, and 16/24 camera changes exactly. It also estimated nonzero shifts in two of six unchanged groups. Test new sessions with independent timing markers before using pooled estimates. No automatic correction.

## Reproduce

Use the pinned front.mp4 and ep.parquet downloads and versions in [VISION.md](VISION.md). No model weights needed. Run here with FFmpeg, NumPy, and PyArrow.

```sh
ffmpeg -v error -threads 6 -i front.mp4 -filter_threads 1 -vf scale=64:48 -vsync 0 -pix_fmt gray -f rawvideo gray.bin
export OPENBLAS_NUM_THREADS=1
python sync.py | diff sync.csv -
python sync.py --pool | diff pool.csv -
```

Reuse real.py to verify pinned commands, parent cuts, and padding. Use only clips with at least 100 nonpadding frames. Calibrate on 54 clips from parents 0–19 and evaluate 76 from parents 20–49. Use Euclidean first differences for state and command, mean absolute grayscale change for video. Compute Pearson correlation against a fixed interior excluding 24 samples per end. Calibration peaks for joint-to-command, joint-to-camera, and command-to-camera were −3, +2, and +5 frames. These are empirical signal relationships, with no independent measurement of sensor latency.

Search unchanged and each single-stream shift from −10 to +10, maximizing mean pair correlation at the expected displaced peaks. Error is summed absolute displacement error across streams in milliseconds, penalizing wrong attribution. The [per-clip results](sync.csv) and [pooled results](pool.csv) cover a single task, one view, and artificial constant offsets. No drift, simultaneous errors, or natural fault labels were tested.
