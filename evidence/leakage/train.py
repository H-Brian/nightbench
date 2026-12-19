"""Fit the two lightweight classifiers, using paired assignments from design.py."""

import csv, json, time
from functools import lru_cache
from pathlib import Path
import torch
from torch import nn
import numpy as np
from design import clips, partitions, ASSIGNMENTS, MODELS, SEEDS

if not __debug__:
    raise SystemExit("Enable Python assertions")
torch.set_num_threads(1)
labels, lengths = clips()
y = torch.tensor(labels, dtype=torch.float32)


@lru_cache(None)
def schedule(n, s):
    generator = torch.Generator().manual_seed(s)
    # Persistent data loaders draw a base seed before the first permutation.
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    return [
        torch.tensor(
            list(torch.utils.data.RandomSampler(range(n), generator=generator))
        ).split(16)
        for e in range(30)
    ]


def fit(seed, model, X, train, val, test):
    torch.manual_seed(seed)
    head = (
        nn.Linear(384, 1)
        if model == "final"
        else nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1))
    )
    opt = torch.optim.SGD(
        head.parameters(), lr=0.003, nesterov=True, momentum=0.9, weight_decay=0.0005
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    pos = y[train].sum().item()
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train) - pos) / pos]))
    best = -1

    def predict(indices):
        with torch.no_grad():
            return torch.cat(
                [
                    torch.sigmoid(head(X[idx]).flatten())
                    for idx in torch.tensor(indices).split(16)
                ]
            ).numpy()

    tr = torch.tensor(train)
    for epoch, batches in enumerate(schedule(len(train), seed)):
        for batch in batches:
            idx = tr[batch]
            opt.zero_grad()
            loss(head(X[idx]).flatten(), y[idx]).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()
        pred = predict(val) >= 0.5
        truth = y[val].numpy() == 1
        tp = (truth & pred).sum()
        prec = tp / pred.sum() if pred.sum() else 0.0
        rec = tp / truth.sum() if truth.sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best:
            best = f1
            weights = {k: t.detach().clone() for k, t in head.state_dict().items()}
            chosen = epoch + 1
    last = predict(test)
    head.load_state_dict(weights)
    return predict(test), last, chosen


def main():
    started = time.time()
    with np.load("features.npz") as arrays:
        inputs = {m: torch.from_numpy(arrays[m]) for m in MODELS}
    plan = {s: partitions(s) for s in ASSIGNMENTS}
    Path("assignments.json").write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    with open("predictions.csv", "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "assignment model seed fold side clip label seen probability final_probability chosen_epoch".split()
        )
        for assign, groups in plan.items():
            for model in MODELS:
                for seed in SEEDS:
                    for g in groups:
                        for side in ("A", "B"):
                            test = g["order"]
                            train = g[side]
                            prob, last, best = fit(
                                seed, model, inputs[model], train, g["val"], test
                            )
                            assert np.isfinite([prob, last]).all()
                            for clip, a, b in zip(test, prob, last):
                                writer.writerow(
                                    [
                                        assign,
                                        model,
                                        seed,
                                        g["fold"],
                                        side,
                                        clip,
                                        labels[clip],
                                        int(clip in train),
                                        float(a),
                                        float(b),
                                        best,
                                    ]
                                )
                    out.flush()
                    print(
                        assign,
                        model,
                        seed,
                        "elapsed",
                        round(time.time() - started, 2),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
