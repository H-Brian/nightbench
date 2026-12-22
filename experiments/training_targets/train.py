"""Paired offline fine-tuning of the public ACT action head on wrist image features."""

from pathlib import Path
import sys, json
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

SEEDS = range(101, 106)
VARIANTS = ["all", "start", "mask", "discard", "placebo"]
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def rules(data, train):
    h = data["human"]
    v = data["valid"]
    first = train & ~h[:, 0]
    cross = first & h.any(1)
    keep = first & ~h.any(1)
    paired = v & ~h
    sham = v.clone()
    # Remove equally long target tails in alternative complete, unassisted
    # chunks. Match on source video and nearest frame offset where possible.
    unused = keep & v.all(1)
    for i in torch.where(cross)[0]:
        assert v[i].all()
        opts = torch.where(unused & (data["file"] == data["file"][i]))[0]
        j = opts[(data["pos"][opts] - data["pos"][i]).abs().argmin()]
        unused[j] = False
        sham[j] &= ~h[i]
    assert int(sham[first].sum()) == int(paired[first].sum())
    assert (sham[first] & h[first]).sum() == h[first].sum()
    return {
        "all": (train, v),
        "start": (first, v),
        "mask": (first, paired),
        "discard": (keep, v),
        "placebo": (first, sham),
    }


def make(data):
    head = nn.Linear(data["weight"].shape[1], 6)
    head.load_state_dict({k: data[k] for k in ("weight", "bias")})
    return head


def fit(data, selection, seed, epochs=10):
    flag, keep = selection
    idx = torch.where(flag)[0]
    assert keep[idx].any(1).all()
    g = torch.Generator().manual_seed(seed)
    head = make(data)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-5, weight_decay=1e-4)
    for epoch in range(epochs):
        for i in idx[torch.randperm(len(idx), generator=g)].split(32):
            pred = head(data["x"][i])
            loss = (F.l1_loss(pred, data["y"][i], reduction="none") * keep[i, :, None]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 10.0)
            opt.step()
    return head


def avg(x):
    return float(np.mean(x))


def summarize(x):
    return {"mean": avg(x), "min": float(min(x)), "max": float(max(x))}


def evaluate(yhat, d, idx):
    g = d["ep"][idx]
    files = d["file"][idx]
    errors = (yhat - d["y"][idx]).abs()
    valid = d["valid"][idx]
    episodes = {}
    for e in torch.unique(g):
        i = g == e
        z = errors[i][valid[i]]
        episodes[str(int(e))] = {
            "mae": float(z.mean()),
            "first": float(errors[i, 0].mean()),
            "component": z.mean(0).tolist(),
            "file": int(files[i][0]),
        }
    mean = lambda k: avg([x[k] for x in episodes.values()])
    return {
        "mae": mean("mae"),
        "first": mean("first"),
        "component": dict(
            zip(NAMES, np.mean([x["component"] for x in episodes.values()], axis=0).tolist())
        ),
        "file": {
            str(int(f)): avg([x["mae"] for x in episodes.values() if x["file"] == f])
            for f in torch.unique(files)
        },
        "episode": {e: x["mae"] for e, x in episodes.items()},
    }


def train_group(data, files):
    train = torch.isin(data["file"], torch.tensor(files))
    test = ~train
    test = test & ~torch.isin(data["file"], torch.tensor([3, 5]))
    assert not data["human"][test].any()
    assert not set(data["ep"][train].tolist()) & set(data["ep"][test].tolist())
    r = rules(data, train)
    y0 = make(data)(data["x"][test]).detach()
    base = evaluate(y0, data, test)
    records = []
    differences = []
    for seed in SEEDS:
        outs = {}
        for label, selection in r.items():
            head = fit(data, selection, seed)
            outs[label] = head(data["x"][test]).detach()
        values = {k: evaluate(x, data, test) for k, x in outs.items()}
        diff = (outs["start"] - outs["mask"]).abs()
        valid = data["valid"][test]
        differences.append(
            dict(
                relative_pct=100 * (values["mask"]["mae"] / values["start"]["mae"] - 1),
                mean_output_shift=float(diff[valid].mean()),
                max_output_shift=float(diff[valid].max()),
                first_output_shift=float(diff[:, 0].mean()),
            )
        )
        records.append(dict(seed=seed, results=values))
    d = {}
    for label, (active, keep) in r.items():
        d[label] = dict(
            examples=int(active.sum()),
            steps_per_seed=10 * ((int(active.sum()) + 31) // 32),
            valid=int(keep[active].sum()),
            human=int((keep[active] & data["human"][active]).sum()),
            mae=summarize([x["results"][label]["mae"] for x in records]),
            first=summarize([x["results"][label]["first"] for x in records]),
        )

    def paired(group):
        out = {}
        for k in base[group]:
            x, y = [avg([r["results"][a][group][k] for r in records]) for a in ["start", "mask"]]
            out[k] = dict(start=x, mask=y, relative_pct=100 * (y / x - 1))
        return out

    return dict(
        train_files=files,
        train_episodes=int(data["ep"][train].unique().numel()),
        heldout_episodes=int(data["ep"][test].unique().numel()),
        heldout_starts=int(test.sum()),
        heldout_valid=int(data["valid"][test].sum()),
        unchanged=base,
        methods=d,
        masked_vs_start={k: summarize([x[k] for x in differences]) for k in differences[0]},
        paired_by_file=paired("file"),
        paired_by_episode=paired("episode"),
        paired_by_component=paired("component"),
        seed_deltas=differences,
        runs=records,
    )


def run(cache, out):
    torch.set_num_threads(1)
    data = load_file(cache)
    assert data["x"].shape == (603, 100, 512)
    assert sorted(data["file"].unique().tolist()) == [0, 3, 5, 6, 7, 9, 10]
    result = train_group(data, [3, 5])
    print(result["methods"], result["masked_vs_start"], flush=True)
    Path(out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
