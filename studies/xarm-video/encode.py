"""Verify historical inputs, then encode each required image once. No learning here."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
import os, sys, json, time, io, hashlib
from pathlib import Path
import numpy as np, duckdb
from PIL import Image

sys.path.insert(0, "orig")
from src.dataset import load_episodes, sample_frame_indices
from src.configs import unique_frame_indices

cfg = json.load(open(Path(__file__).resolve().with_name("manifest.json")))
raw = Path("raw")
out = Path("run")
out.mkdir(exist_ok=True)


def checked(path, s):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == s, path
    return path


con = duckdb.connect()
con.execute("set threads=1")
data = []
for i, digest in enumerate(cfg["sha256"]):
    fn = checked(raw / f"pre_file-{i:03}.parquet", digest)
    data.extend(
        con.execute(
            'select episode_index, frame_index, "next.reward", "observation.image".bytes from read_parquet(?)',
            [str(fn)],
        ).fetchall()
    )
con.close()
assert len(data) == 34675
meta = {
    name: load_episodes("orig/results/xarm_" + name + "/meta")
    for name in ("push", "combo")
}
seq = {}
peak = np.full(800, -np.inf)
counts = np.zeros(800, int)
frames = {}
byid = {}
for i, (ep, fr, r, im) in enumerate(data):
    peak[ep] = max(peak[ep], r)
    counts[ep] += 1
    h = hashlib.sha256(im).digest()
    if (ep, fr) in byid:
        assert byid[ep, fr] == h
    byid[ep, fr] = h
    frames[h] = im
assert len(byid) == 20000
allseq = []
for name, episodes in meta.items():
    for i, e in enumerate(episodes):
        k = i % 800
        assert (
            e.episode_index == i
            and e.length == counts[k]
            and e.max_reward == peak[k]
            and e.label == int(peak[k] >= -0.25)
        )
        loc = unique_frame_indices(e.length)
        assert len(loc) == len(e.frame_global_indices)
        idx = dict(zip(loc, e.frame_global_indices))
        s = []
        for pos in loc:
            j = idx[pos]
            assert j // len(data) == i // 800
            ep, fr, _, image = data[j % len(data)]
            assert ep == k and fr == pos // (e.length // 25)
            s.append(hashlib.sha256(image).digest())
        if name == "push":
            allseq.append(s)
            seq[k] = dict(zip(loc, s))
        else:
            assert s == allseq[k]
y = (peak >= -0.25).astype(np.int64)
np.savetxt(
    out / "labels.csv",
    np.c_[y, counts],
    fmt="%d",
    delimiter=",",
    header="labels,length",
    comments="",
)
print(
    "Verified",
    len(allseq),
    "pairs,",
    len(set(tuple(x) for x in allseq)),
    "unique. Positives",
    sum(y),
    flush=True,
)
chosen = {}
lookup = {}
for kind, n, mode in [
    ("logreg", 1, "last"),
    ("avgpool", 8, "uniform"),
    ("last8", 8, "last"),
]:
    table = []
    for i in range(800):
        row = []
        for p in sample_frame_indices(counts[i], n, mode):
            h = seq[i][p]
            row.append(chosen.setdefault(h, len(chosen)))
        table.append(row)
    assert len(set(map(tuple, table))) == 800
    lookup[kind] = np.array(table)
    print(kind, len(chosen), "cumulative frames", flush=True)
np.savez(out / "indices.npz", **lookup)
if "--check" in sys.argv:
    sys.exit()
import torch, timm
from torchvision import transforms
from safetensors.torch import load_file

torch.set_num_threads(int(os.environ.get("NB_THREADS", "6")))
model = timm.create_model(cfg["model"].split("/")[1], pretrained=False)
model.load_state_dict(
    load_file(str(checked(Path("weights/model.safetensors"), cfg["model_sha256"]))),
    strict=True,
)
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
l = list(chosen)
cls = np.empty((len(l), 384), np.float16)
patch = np.lib.format.open_memmap(
    out / "patches.npy", mode="w+", dtype=np.float16, shape=(len(l), 196, 384)
)
start = time.time()
k = 0
with torch.inference_mode():
    for kind, idx in lookup.items():
        until = int(idx.max()) + 1
        while k < until:
            stop = min(k + 32, until)
            x = torch.stack(
                [
                    tf(Image.open(io.BytesIO(frames[h])).convert("RGB"))
                    for h in l[k:stop]
                ]
            )
            z = model.forward_features(x)
            cls[k:stop] = z[:, 0].numpy()
            patch[k:stop] = z[:, 1:].numpy()
            k = stop
            if k % 320 == 0 or k == until or k == 32:
                print(
                    k,
                    "of",
                    len(l),
                    "seconds",
                    round(time.time() - start, 2),
                    flush=True,
                )
        patch.flush()
        if kind == "logreg":
            a = cls[idx[:, 0]].astype(np.float32)
        elif kind == "avgpool":
            # The original head's first operation is the same mean over all 8 x 196 tokens.
            a = np.stack(
                [
                    torch.from_numpy(patch[row].astype(np.float32))
                    .reshape(-1, 384)
                    .mean(0)
                    .numpy()
                    for row in idx
                ]
            )
        else:
            continue
        np.save(out / (kind + ".npy"), a)
assert np.isfinite(cls).all() and k == len(chosen)
(out / "complete").write_text(str(k) + "\n")
