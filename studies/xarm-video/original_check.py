"""Run one baseline via the repository's unmodified train_one. CPU-only consistency check."""

import sys, tempfile, json
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, "orig")
import src.train as training
from src.train import train_one
from src.configs import all_configs

if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--native-workers" not in sys.argv:
        # This runtime cannot transfer tensors between data-loader workers. Use one
        # in-process loader. Advance the same initial seed draw as persistent workers.
        def local_loader(ds, batch_size, shuffle, seed):
            g = torch.Generator().manual_seed(seed)
            torch.empty((), dtype=torch.int64).random_(generator=g)
            sampler = (
                torch.utils.data.RandomSampler(ds, generator=g) if shuffle else None
            )
            return torch.utils.data.DataLoader(
                ds,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=0,
                generator=torch.Generator().manual_seed(seed),
            )

        training._make_loader = local_loader
    meta = Path("orig/results/xarm_combo/meta")
    data = json.load(open(meta / "episodes.json"))
    rows = np.array([d["frame_global_indices"][-1] for d in data])
    cls = np.load("run/logreg.npy")
    assert len(set(rows)) == 1600
    cfg = next(c for c in all_configs() if c.name == "logreg_s0")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Only CLS is read by logreg. A small array supplies the unused patch dimensions.
        np.savez(
            p / "features.npz",
            row_index=rows,
            cls=np.tile(cls, (2, 1)).astype("float16"),
            patches=np.empty((0, 196, 384), np.float16),
        )
        result = train_one(cfg, str(meta), str(p / "features.npz"), str(p))
        prob = np.load(p / "logreg_s0_preds.npz")["y_prob"]
        other = json.loads(open("run/logreg.jsonl").readline())
        assert result["val_f1_best"] == other["best_val_f1"]
        assert result["test_acc"] == other["accuracy"]
        np.testing.assert_allclose(prob, np.array(other["prob"]), atol=1e-6, rtol=0)
        print(
            "Maximum absolute difference",
            abs(prob - other["prob"]).max(),
            "acc",
            result["test_acc"],
        )
