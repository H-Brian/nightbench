# Can a tiny motion index find a clip’s source?

**[Visual fingerprint follow-up](VISION.md)** · Adding a camera reduced false links on the mug task. Calibration changed the size of the gain.

**[Real SO-101 follow-up](SO101.md)** · Compressed search retrieved all 237 long crops in five guesses. It also missed true successors. Keep automatic leakage flags disabled.

**Decision — shortlist for human review only.** On [PushT](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19), a 32-byte signature retained most of the five-candidate retrieval performance of a 512-byte vector. Do not infer leakage from similarity alone.

We adapted the rotation and scalar compression idea from [TurboQuant](https://arxiv.org/abs/2504.19874) to robot motion search. This independent NumPy implementation uses four approximate Gaussian Lloyd-Max levels and a shared random orthogonal matrix. It omits residual correction and uses decoded cosine ranking. No upstream code or weights required. This is an exploratory adaptation, with no novelty or full algorithm reproduction claim.

## Test

Each of 206 simulated demonstrations supplies one 32-frame query near its midpoint, offset by two frames from the four-frame indexing grid. The 4,890 indexed windows include close temporal neighbors. The correct source is the recorded episode ID, excluded from features. Rank distinct episodes by best window cosine, with full precision queries. Repeat after excluding the true episode to test false referrals at an illustrative 0.95 cutoff.

| State and action representation | First correct | Correct in five |
|---|---:|---:|
| Per-window centered float32 |54|137|
| Centered uniform 2-bit |34|119|
| Centered rotated 2-bit |48–59|127–150|
| Fixed origin float32 |131|202|
| Fixed origin uniform 2-bit |54|137|
| Fixed origin rotated 2-bit |134–147|200–203|

Ranges span five rotations of the same data. After seeing weak centered retrieval we tried subtracting a fixed 256 from all coordinates, preserving workspace location. This follow-up is exploratory. Common trajectories can look alike when shifted to a common center.

**Threshold failure.** With fixed origin float32, 196 of 206 queries still reached 0.95 against another episode after source removal. With rotated two-bit vectors, only 0–3 did, but just 1–9 correct matches cleared the cutoff with the source present. Scores change scale under compression. See [all counts](results.txt).

Packed signatures occupy 156,480 bytes plus a 65,536-byte rotation versus 2,503,680 bytes for float32, excluding common IDs and overhead. This pilot decodes before scoring and makes no runtime memory or speed claim. Two CPU runs took about 1.2–1.5 seconds each inside the script and produced identical counts.

These queries overlap their sources by 30 frames. No real-world leakage prevalence, camera evidence, or physical robot performance measured. Before integration, repeat on independently mapped SO-101 clips with missing sources, coordinate drift, and different start positions. Stop if the shortlist loses practical recall against full precision or false referrals overwhelm review.

## Reproduce

Python 3.12, NumPy 2.3.5, PyArrow 25.0.1. Download only the pinned public motion table. The script verifies its digest and bit packing.

```sh
curl -fL https://huggingface.co/datasets/lerobot/pusht/resolve/7628202a2180972f291ba1bc6723834921e72c19/data/chunk-000/file-000.parquet -o data.parquet
OPENBLAS_NUM_THREADS=1 python pilot.py data.parquet > run.txt
diff results.txt run.txt
```
