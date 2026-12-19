"""Verify input versions and freeze PushT video representations on CPU."""

import hashlib, json, io, time, shutil, urllib.request
from pathlib import Path
import duckdb
import numpy as np
from PIL import Image

if not __debug__:
    raise SystemExit("Use Python assertions for integrity checks.")
folder = Path("raw")
folder.mkdir(exist_ok=True)
source = json.loads(Path(__file__).with_name("sources.json").read_text())


def get(url, name, sha):
    path = folder / name
    if not path.exists():
        tmp = folder / (name + ".part")
        with urllib.request.urlopen(url, timeout=180) as stream, tmp.open("wb") as fp:
            shutil.copyfileobj(stream, fp)
        assert hashlib.sha256(tmp.read_bytes()).hexdigest() == sha
        tmp.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return str(path)


def data(ds):
    rev, sha = source[ds]
    return get(
        f"https://huggingface.co/datasets/lerobot/{ds}/resolve/{rev}/data/chunk-000/file-000.parquet",
        ds + ".parquet",
        sha,
    )


repo = "lerobot/xarm_push_medium_replay_image"
xarm = [
    get(
        f"https://huggingface.co/datasets/{repo}/resolve/{source['repos'][repo]}/data/chunk-000/file-{k:03}.parquet",
        f"x{k}.parquet",
        s,
    )
    for k, s in enumerate(source["sha256"])
]
weights = get(
    f"https://huggingface.co/{source['model']}/resolve/{source['model_ref']}/model.safetensors",
    "model.safetensors",
    source["model_sha256"],
)
with duckdb.connect() as db:
    db.execute("set threads=1")
    rows = db.execute(
        'select episode_index, frame_index,"next.reward","observation.image".bytes,"observation.state",action from read_parquet(?) order by 1,2',
        [data("pusht_image")],
    ).fetchall()
    ref = db.execute(
        'select episode_index, frame_index,"next.reward","observation.state",action from read_parquet(?) order by 1,2',
        [data("pusht")],
    ).fetchall()
    assert len(rows) == len(ref) == 25650
    assert all(a[:2] == b[:2] and a[4:] == b[3:] for a, b in zip(rows, ref))
    baseline = {
        h[0]
        for h in db.execute(
            'select distinct sha256("observation.image".bytes) from read_parquet(?)',
            [xarm],
        ).fetchall()
    }
    assert baseline
frames = [[] for _ in range(206)]
peaks = np.full((206, 2), -np.inf)
for (i, f, v, b, *_), (j, g, w, *_) in zip(rows, ref):
    assert i == j and len(frames[i]) == f == g
    frames[i].append(b)
    peaks[i] = np.maximum(peaks[i], [v, w])
assert np.isfinite(peaks).all()
digests = [[hashlib.sha256(b).hexdigest() for b in seq] for seq in frames]
all_pusht = {h for seq in digests for h in seq}
assert len({tuple(seq) for seq in digests}) == 206
assert not (baseline & all_pusht)
selected = []
images = {}
for i, seq in enumerate(frames):
    spots = [len(seq) - 1] + [(k * len(seq)) // 8 for k in range(8)]
    sel = [digests[i][p] for p in spots]
    selected.append(sel)
    for h, p in zip(sel, spots):
        images.setdefault(h, seq[p])
assert len({s[0] for s in selected}) == len({tuple(s[1:]) for s in selected}) == 206
labels = (peaks >= 0.5).astype(int)
assert labels.sum(0).tolist() == [62, 206]
with open("clips.csv", "w") as out:
    print(
        "clip,frames,image_peak,alternative_peak,label,last_digest,eight_sequence_digest",
        file=out,
    )
    for i, (seq, s) in enumerate(zip(frames, selected)):
        print(
            i,
            len(seq),
            *peaks[i],
            labels[i, 0],
            s[0],
            hashlib.sha256("".join(s[1:]).encode()).hexdigest(),
            sep=",",
            file=out,
        )
summary = dict(
    xarm_unique_encoded_images=len(baseline),
    pusht_unique_encoded_images=len(all_pusht),
    shared_encoded_images=len(baseline & all_pusht),
    distinct_clips=206,
    selected_distinct_images=len(images),
    label_totals=labels.sum(0).tolist(),
)
Path("screen.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary, flush=True)
import torch, timm
from torchvision import transforms
from safetensors.torch import load_file

torch.set_num_threads(3)
model = timm.create_model(source["model"].split("/")[1], pretrained=False)
model.load_state_dict(load_file(weights), strict=True)
model.reset_classifier(0)
model.eval()
tf = transforms.Compose(
    [
        transforms.Resize(224, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
ids = {h: i for i, h in enumerate(images)}
names = list(images)
start = time.time()
with torch.inference_mode():
    last = np.empty((len(ids), 384), np.float16)
    patches = np.empty((len(ids), 196, 384), np.float16)
    for k in range(0, len(ids), 32):
        stop = min(len(ids), k + 32)
        x = torch.stack(
            [
                tf(Image.open(io.BytesIO(images[h])).convert("RGB"))
                for h in names[k:stop]
            ]
        )
        z = model.forward_features(x)
        last[k:stop] = z[:, 0].numpy()
        patches[k:stop] = z[:, 1:].numpy()
        if k % 160 == 0 or stop == len(ids):
            print(stop, len(ids), round(time.time() - start, 2), flush=True)
    final = np.array([last[ids[s[0]]] for s in selected], dtype=np.float32)
    avg = np.stack(
        [
            torch.from_numpy(patches[[ids[h] for h in s[1:]]].astype(np.float32))
            .reshape(-1, 384)
            .mean(0)
            .numpy()
            for s in selected
        ]
    )
    assert final.shape == avg.shape == (206, 384) and np.isfinite([final, avg]).all()
    np.savez("features.npz", final=final, average=avg)
