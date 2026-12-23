import sys, csv
import numpy as np
import torch
import task
from policy import model, T, H, PHASE


@torch.no_grad()
def evaluate(mode, seed, first, count, replay=False):
    params, stats = torch.load(f"{mode}_{seed}.pt", weights_only=True)
    net = model()
    net.load_state_dict(params)
    net.eval()
    xm, xs, ym, ys, cm, cs = [v.numpy() for v in stats]
    e = task.make()
    rows = []
    for scene in range(first, first + count):
        start, target, c = task.reset(e, scene)
        trace = []
        for t in range(0, T, H):
            s = (e.data.qpos[e._qpos_addrs] - xm) / xs
            env = np.r_[(c - cm) / cs, PHASE[t]]
            a = net({"s": torch.Tensor(s[None]), "env": torch.Tensor(env[None])})[0][
                0
            ].numpy()
            for cmd in a * ys + ym:
                task.step(e, cmd)
                trace.append(task.score(e, start, target))
        rows.append([mode, seed, scene, *task.result(e, trace)])
    e.close()
    if replay:
        assert count == 1
        return rows[0], np.array(trace)
    print(
        mode,
        seed,
        len(rows),
        np.sum(np.array(rows)[:, 3:6].astype(int), axis=0),
        flush=True,
    )
    with open(f"{mode}_{seed}.csv", "w") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(int, sys.argv[2:]))
