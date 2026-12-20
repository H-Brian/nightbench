"""Full original last-eight-frame temporal head, trained against frozen cached image patch features.
With no arguments, time real CPU updates and discard them. --train runs the selected seeds.
"""

import argparse, time, os
from audit import scores, out, y, json, np
import torch
from src.model import TemporalEncoder
from src.train import set_seed
from fit import order


def batch(X, ix, ids, device):
    return torch.from_numpy(X[ix[np.asarray(ids)]].astype(np.float32)).to(device)


def trial(case, seed, device, train, bs, steps):
    x = np.load(out / "patches.npy", mmap_mode="r")
    ix = np.load(out / "indices.npz")["last8"]
    set_seed(seed)
    m = TemporalEncoder().to(device)
    s = next(
        row for row in json.load(open(out / "partitions.json")) if row["name"] == case
    )
    tr, va, te = [np.array(s[k]) for k in ("train", "val", "test")]
    pos = sum(y[tr])
    labels = torch.tensor(y, dtype=torch.float32, device=device)
    lossfn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [(len(tr) - pos) / pos], device=device, dtype=torch.float32
        )
    )
    opt = torch.optim.SGD(
        m.parameters(), lr=0.003, momentum=0.9, weight_decay=0.0005, nesterov=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    best = -1
    times = []

    def predict(ids):
        m.eval()
        with torch.no_grad():
            pieces = [
                torch.sigmoid(m(batch(x, ix, ids[j : j + 16], device)))
                for j in range(0, len(ids), 16)
            ]
            return torch.cat(pieces).cpu().numpy()

    if train:
        assert bs == 16
        assert (out / "complete").exists(), "Finish all feature extraction first"
    for epoch, perm in enumerate(order(len(tr), seed)):
        m.train()
        for inds in tr[perm.numpy()]:
            if not train:
                inds = inds[:bs]
            inputs = (
                batch(x, ix, inds, device)
                if (out / "complete").exists()
                else torch.randn(bs, 8, 196, 384, device=device)
            )
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            opt.zero_grad()
            loss = lossfn(m(inputs), labels[inds])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            if not train:
                print(bs, "examples", times[-1], "seconds", flush=True)
                if len(times) >= steps:
                    return
        sched.step()
        _, f = scores(y[va], predict(va))
        if f > best:
            best = f
            best_epoch = epoch
            weights = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        print("epoch", epoch, "val F1", f, "best", best, flush=True)
    m.load_state_dict(weights)
    prob = predict(te)
    acc, f = scores(y[te], prob)
    d = dict(
        seed=seed,
        case=case,
        accuracy=acc,
        f1=f,
        best_epoch=best_epoch,
        best_val_f1=best,
        prob=prob.tolist(),
    )
    (out / f"temporal-{case}-{seed}.json").write_text(json.dumps(d))
    print(case, seed, acc, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--cases", nargs="+", default=["grouped42"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.getenv("NB_THREADS", "3")))
    for tag in args.cases:
        for seed in args.seeds:
            trial(tag, seed, device, args.train, args.batch, args.steps)
            if not args.train:
                break
