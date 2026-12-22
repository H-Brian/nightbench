"""Short, explicitly takeover-heavy ACT fine-tuning contrast with real cameras."""

import sys, json, gc, hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
from rollouts import Reference, load, CAM, STATE, EPISODES, TRAIN_FILES
from probe import take, target_mask
from extract import process, policy, make_act_pre_post_processors


def run(root, model, scales, dest, mode="primary"):
    assert mode in ("primary", "reverse")
    reverse = mode == "reverse"
    seed = 1003 if reverse else 1002
    torch.set_num_threads(2)
    pin = json.loads(Path(__file__).with_name("results").joinpath("scales.json").read_text())
    assert hashlib.sha256(Path(scales).read_bytes()).hexdigest() == pin["sha256"]
    state = load_file(scales)
    stats = {k: {s: state[k + "." + s] for s in ["mean", "std"]} for k in (STATE, CAM, "action")}
    net, _, base = policy(model)
    pre, _ = make_act_pre_post_processors(net.config, stats)
    ds = load(root, extras=True)
    ref = Reference(root)
    for k in (STATE, "action"):
        for s in ["mean", "std"]:
            assert torch.equal(stats[k][s], torch.as_tensor(ds.meta.stats[k][s], dtype=torch.float32))
    for s in ["mean", "std"]:
        assert torch.equal(stats[CAM][s], base[CAM][s])
    held = [e for e in EPISODES if int(ref.file[e]) not in TRAIN_FILES]
    assert len(held) == 29
    test = []
    for j in range(0, len(held), 4):
        b, h = take(ds, ref, [(e, 60) for e in held[j : j + 4]])
        assert not h.any() and not b["action_is_pad"].any()
        test.append(process(b, pre, stats))
    train = []
    for delay in (25, 50, 75) if reverse else (75, 50, 25):
        b, h = take(ds, ref, [(e, i - delay) for e, i in ref.switches.items()])
        assert h.sum() == 5 * (100 - delay) and not b["action_is_pad"].any()
        train.append((process(b, pre, stats), h))
    truth = torch.cat([b["action"] for b in test])

    def score():
        pred = torch.cat([net.predict_action_chunk({k: b[k] for k in (STATE, CAM)}) for b in test])
        err = (truth - pred).abs()
        mae = err.mean((1, 2))
        files = ref.file[held]
        return pred, dict(
            mae=float(mae.mean()),
            first=float(err[:, 0].mean()),
            by_episode={str(e): float(x) for e, x in zip(held, mae)},
            by_file={str(f): float(mae[files == f].mean()) for f in files.unique().tolist()},
        )

    before, initial = score()
    init = {k: v.detach().clone() for k, v in net.state_dict().items()}
    result = dict(unchanged=initial, seed=seed)
    outputs = {}
    for name in ("include", "exclude", "front") if reverse else ("include", "exclude"):
        net.load_state_dict(init)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=1e-4, foreach=False)
        net.train()
        losses = []
        for batch, h in train:
            pad = batch["action_is_pad"]
            mask = target_mask(pad, h) if name == "exclude" else pad
            if name == "front":
                mask = target_mask(pad, h.flip(1))
            opt.zero_grad(set_to_none=True)
            loss, info = net({**batch, "action_is_pad": mask})
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            assert torch.isfinite(g)
            opt.step()
            losses.append(
                dict(loss=float(loss.detach()), valid=int((~mask).sum()), human=int((~mask & h).sum()))
            )
            print(name, losses[-1], flush=True)
        opt.zero_grad(set_to_none=True)
        del opt
        gc.collect()
        outputs[name], result[name] = score()
        result[name]["batches"] = losses
    z = (outputs["include"] - outputs["exclude"]).abs()
    result["relative_error_pct"] = 100 * (result["exclude"]["mae"] / result["include"]["mae"] - 1)
    result["mean_command_difference"] = float(z.mean())
    result["max_command_difference"] = float(z.max())
    result["mean_difference_per_component_in_recorded_units"] = (
        (z * stats["action"]["std"]).mean((0, 1)).tolist()
    )
    result["mean_first_command_difference"] = float(z[:, 0].mean())
    Path(dest).write_text(json.dumps(result, indent=2) + "\n")
    print(result["relative_error_pct"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
