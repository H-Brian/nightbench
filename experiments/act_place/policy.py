"""CPU training using the pinned LeRobot ACT module, including the VAE."""

from types import SimpleNamespace as NS
from pathlib import Path
import sys, hashlib, math, time
import torch, einops
from torch import nn, Tensor
import torch.nn.functional as F
from collections.abc import Callable
from typing import Any
from itertools import chain
import numpy as np

torch.set_num_threads(1)
T = 400
H = 10
CLOCK = np.arange(T) / T
PHASE = np.column_stack(
    [CLOCK * 2 - 1]
    + [
        op(2 * np.pi * freq * CLOCK)
        for freq in (1, 2, 3, 4, 6, 8)
        for op in (np.sin, np.cos)
    ]
)


def model():
    data = Path("modeling_act.py").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "c6c20780001336efed882d56ebb69c97297f4d2131cb5a76c2669a49bd118c8d"
    ):
        raise ValueError("Unexpected LeRobot source")
    ns = dict(
        globals(),
        ACTConfig=NS,
        OBS_STATE="s",
        OBS_ENV_STATE="env",
        OBS_IMAGES="images",
        ACTION="a",
    )
    exec(
        compile(
            data[data.index(b"class ACT(nn.Module):") :], "modeling_act.py", "exec"
        ),
        ns,
    )
    return ns["ACT"](
        NS(
            action_feature=NS(shape=(6,)),
            robot_state_feature=NS(shape=(6,)),
            env_state_feature=NS(shape=(16,)),
            image_features={},
            use_vae=True,
            latent_dim=8,
            chunk_size=H,
            dim_model=64,
            dim_feedforward=128,
            n_heads=4,
            n_encoder_layers=1,
            n_decoder_layers=1,
            n_vae_encoder_layers=1,
            dropout=0.0,
            feedforward_activation="relu",
            pre_norm=True,
        )
    )


def offset(q, y):
    # Compare changes in measured joints and target commands on interior frames.
    t = np.arange(36, T - 36)
    v = np.diff(q, axis=1)[:, t]
    u = np.diff(y, axis=1)
    return (
        np.argmin(
            [np.mean((v - u[:, t + j]) ** 2, axis=(1, 2)) for j in range(-16, 17)],
            axis=0,
        )
        - 16
    )


def shift(a, d):
    index = np.clip(np.arange(T)[None, :] - np.asarray(d).reshape(-1, 1), 0, T - 1)
    return a[np.arange(len(a))[:, None], index]


def training(mode):
    d = np.load("demos.npz")
    ref = int(np.median(offset(d["q"][:10], d["y"][:10])))
    x, y, c = [d[k][10:] for k in ("q", "y", "c")]
    delays = (
        np.random.default_rng(20261223).permutation(np.tile([-12, -5, 0, 5, 12], 16))
        if "mix" in mode
        else np.full(len(x), int(mode.split("_")[-1]))
    )
    log = shift(y, delays)
    est = offset(x, log) - ref
    target = shift(log, -est) if mode.startswith("fix") else log
    print(
        mode,
        "reference",
        ref,
        "exact",
        sum(est == delays),
        "different frames",
        np.any(target != y, axis=-1).sum(),
        flush=True,
    )
    env = np.concatenate(
        [
            np.repeat(((c - c.mean(0)) / c.std(0))[:, None], T, axis=1),
            np.broadcast_to(PHASE, (len(c), T, 13)),
        ],
        axis=2,
    )
    stats = [
        x.mean((0, 1)),
        x.std((0, 1)),
        target.mean((0, 1)),
        target.std((0, 1)),
        c.mean(0),
        c.std(0),
    ]
    arrays = [(x - stats[0]) / stats[1], env, (target - stats[2]) / stats[3]]
    return [torch.tensor(a, dtype=torch.float32) for a in arrays], stats


def train(mode, seed, steps):
    start = time.perf_counter()
    torch.manual_seed(seed)
    (x, e, y), stats = training(mode)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for i in range(steps):
        ep = torch.randint(len(x), (64,))
        t = torch.randint(T - H + 1, (64,))
        acts = y[ep[:, None], t[:, None] + torch.arange(H)]
        batch = {
            "s": x[ep, t] + 0.04 * torch.randn(64, 6),
            "env": e[ep, t],
            "a": acts,
            "pad.time.action": torch.zeros(64, H, dtype=torch.bool),
        }
        pred, (mu, logvar) = net(batch)
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
        error = F.l1_loss(pred, acts)
        loss = error + 10 * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % 250 == 0:
            print(
                mode,
                seed,
                i + 1,
                round(error.item(), 5),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    torch.save(
        (net.state_dict(), [torch.tensor(s) for s in stats]), f"{mode}_{seed}.pt"
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
