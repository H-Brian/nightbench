"""Train the two original classifier heads using exactly their original update schedule.
The fixed feature averages can be computed once. No trainable layer precedes them.
"""

import sys, time
from functools import lru_cache
from audit import json, np, scores, out, y
import torch
from src.model import LogRegBaseline, AvgPoolBaseline
from src.train import set_seed

torch.set_num_threads(1)


@lru_cache(None)
def order(n, seed):
    # Persistent workers: one base-seed draw per loader, not per epoch.
    g = torch.Generator().manual_seed(seed)
    torch.empty((), dtype=torch.int64).random_(generator=g)
    return [
        torch.tensor(list(torch.utils.data.RandomSampler(range(n), generator=g))).view(
            -1, 16
        )
        for _ in range(30)
    ]


def fit(X, kind, s, seed, save_last=False):
    set_seed(seed)
    tr, va, te = [
        torch.tensor(s[k], dtype=torch.long) for k in ("train", "val", "test")
    ]
    labels = torch.tensor(y, dtype=torch.float32)
    yt = labels[tr]
    pos = yt.sum().item()
    objective = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(len(yt) - pos) / pos])
    )
    model = LogRegBaseline() if kind == "logreg" else AvgPoolBaseline()
    if kind != "logreg":
        X = X[:, None, None, :]
    opt = torch.optim.SGD(
        model.parameters(), lr=0.003, momentum=0.9, weight_decay=0.0005, nesterov=True
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    best = -1
    first_loss = 0.0

    def predict(which):
        with torch.no_grad():
            return torch.cat(
                [torch.sigmoid(model(X[v])) for v in which.split(16)]
            ).numpy()

    for epoch, batches in enumerate(order(len(tr), seed)):
        model.train()
        for r in tr[batches].unbind():
            loss = objective(model(X[r]), labels[r])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if epoch == 0:
                first_loss += float(loss.detach()) * 16
        schedule.step()
        model.eval()
        _, f = scores(y[va.numpy()], predict(va))
        if f > best:
            best = f
            best_epoch = epoch
            weights = {k: t.detach().clone() for k, t in model.state_dict().items()}
    final = predict(te).tolist() if save_last else None
    model.load_state_dict(weights)
    pred = predict(te)
    assert np.isfinite(pred).all()
    acc, f1 = scores(y[te.numpy()], pred)
    return dict(
        **({"last_prob": final} if save_last else {}),
        model=kind,
        case=s["name"],
        seed=seed,
        accuracy=acc,
        f1=f1,
        best_val_f1=best,
        best_epoch=best_epoch,
        initial_loss=first_loss / len(tr),
        prob=pred.tolist(),
    )


if __name__ == "__main__":
    kind = sys.argv[1]
    samples = json.load(open(out / "partitions.json"))
    X = torch.from_numpy(np.load(out / (kind + ".npy")))
    start = time.time()
    with open(out / (kind + ".jsonl"), "w") as f:
        for row in samples:
            vals = []
            for seed in range(3):
                res = fit(X, kind, row, seed)
                f.write(json.dumps(res) + "\n")
                f.flush()
                vals.append(round(res["accuracy"], 4))
            print(
                kind,
                row["name"],
                vals,
                "elapsed",
                round(time.time() - start, 2),
                flush=True,
            )
