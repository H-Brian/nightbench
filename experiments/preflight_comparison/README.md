# Can a dataset check tell which picture went with a command?

**One missing picture changed 34 of 40 command–image pairs** in a synthetic recording loaded by LeRobot 0.7.1. The last command received the first picture from the next recording. Nightbench warned that this could happen. Only the numbers we put into the pictures let us count the wrong pairs.

**A repeated picture alone is ambiguous.** When we dropped picture 6 and doubled picture 30, the file had the expected length but 24 commands got the wrong picture. A legitimate pause produced the same Nightbench warning at exactly the same position, with all commands correctly paired. Inspect the recording and capture logs before dropping data.

## What each tool reported

We ran all three command-line tools on the same eight local datasets. Each row shows the extra signals relative to the intact recording. “None” means no additional alert about this change.

| Change to recording A | Wrong pairs in A | lerobot-doctor | lerobot-dataset-lint | Nightbench with video |
|---|---:|---|---|---|
| Intact | 0/40 | None | None | None |
| Drop 6 | 34/40 | None | None | Next recording at risk |
| Drop 6–7 | 34/40 | None | V002 | Next recording at risk |
| Drop 6–8 | 34/40 | Video Integrity | V002 | Next recording at risk |
| Drop 6, duplicate 30 | 24/40 | None | None | Repeated picture |
| Pause both command and picture for one frame | 0/40 | None | None | Repeated picture |
| Constant sensor in both recordings, saved spread zero | 0/40 | Constant channel | M005 | None |
| Same readings, saved spread 0.00000191 | 0/40 | Constant channel | None | Saved spread conflicts with readings |

The checks answer different questions. [Doctor 0.2.0](https://pypi.org/project/lerobot-doctor/0.2.0/) warns when the count for the whole video differs by more than two frames. It also found the constant channel in both files under Data Distribution and Anomaly Detection. [Lint 0.3.0 at e9027fa](https://github.com/easyrider11/lerobot-dataset-lint/blob/e9027fa838b8c3d22b29da7cbdc04b020dac06b8/src/lerobot_lint/checks.py) checks video spans without decoding. V002 allows a 1.5-frame shortfall. M005 warns about a saved standard deviation below 0.00000001. The two- and three-drop cases were added after reading those thresholds.

Nightbench uses a half-frame threshold and checks neighboring segments. Short spans left its separate repeat check uncertain because it could only compare the 39 adjacent pairs in B. For intact lengths it compared all 78 pairs within A and B. Consecutive pictures matched pixel for pixel at index 30 in both the duplicate and pause cases. Lossy compression can hide repeats. Some standalone videos use inclusive end times, where a one-frame shortfall can be harmless.

On every case Doctor warned that both recordings were shorter than 50 commands. Lint reported a continuous gripper range (G001, informational). Nightbench skipped camera order, model and split checks because there was one camera, no model and no split. [Saved counts and flags](evidence.json) include these shared results.

## How we checked the answers

[The generator](fixtures.py) writes two 40-row episodes at 30 Hz to a shared H.264 video using the LeRobot v3 writer. We injected edits before encoding. The first action value and each picture carry matching IDs, 0–39 in A and 100–139 in B. During the pause, both the command and image repeat 29 at index 30. [The independent check](observe.py) decodes the file and verifies the pictures actually returned in a PyAV-backed LeRobot batch requesting only A. A loss at 6 shifts commands 6–39. Duplicating 30 restores alignment at 30.

The constant-channel pair differs only in one global statistic. We set wrist roll to the same float32 value in all 80 state rows and saved either zero or the small positive spread calculated with NumPy float32. We deliberately edited that number. This does not implicate the current writer.

These are constructed examples of tool behavior. They cannot estimate real-world error rates or training impact. No model ran and no hardware moved. See the [original recorder study](../video_boundary/) for a real queue timeout under an injected stall.

## Run it locally

From this directory, check the saved evidence and print a summary with Python alone.

```sh
python test_comparison.py
```

For fresh runs use a clean Python 3.12 environment on Linux with Git and FFmpeg. Keep assertions enabled. Use new paths for the synthetic datasets and results.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt -e ../..
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python fixtures.py "$work/data"
python compare.py "$work/data" "$work/results.json"
cmp evidence.json "$work/results.json"
```

[compare.py](compare.py) runs the modules behind these commands on every folder. It stores aggregate measurements only. We used the published Doctor wheel and the Lint source revision in [requirements.txt](requirements.txt).

```sh
lerobot-doctor check "$work/data/short" --json
lerobot-lint "$work/data/short" --json
nightbench preflight "$work/data/short" --video --format json
```
