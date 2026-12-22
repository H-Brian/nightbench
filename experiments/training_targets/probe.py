"""Real ACT gradient and update probe with fixed random numbers and matched held-out inputs."""

import sys, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from rollouts import load, Reference, STATE, CAM
from extract import policy, process
from lerobot.policies.act.processor_act import make_act_pre_post_processors


def take(ds, ref, pairs):
    indices = [ref.offsets[e] + f for e, f in pairs]
    b = next(iter(DataLoader(Subset(ds, indices), batch_size=len(indices))))
    h = ref.check(b)
    assert b["episode_index"].tolist() == [e for e, _ in pairs]
    return b, h


def target_mask(pad, human):
    if (
        pad.dtype != torch.bool
        or human.dtype != torch.bool
        or pad.shape != human.shape
        or pad.ndim != 2
    ):
        raise ValueError("Need two [batch, horizon] boolean masks")
    mask = pad | human
    if mask.all(1).any():
        raise ValueError("Remove fully masked starts before training")
    return mask


def trial(net, b, h, test, method, change, seed, check_pad=False):
    net.train()
    net.zero_grad(set_to_none=True)
    pad = b["action_is_pad"]
    joint = target_mask(pad, h)
    y = b["action"].detach().clone()
    if change:
        if check_pad:
            y[pad] = 0
        else:
            assert not pad.any() and h[:, 50:].all() and not h[:, :50].any()
            y[:, 50:] = y[:, 49:50].clone()
    y.requires_grad_(True)
    buf = []
    hook = net.model.action_head.register_forward_hook(lambda m, i, o: buf.append(o))
    torch.manual_seed(seed)
    loss, meta = net({**b, "action": y, "action_is_pad": joint if method == "both" else pad})
    hook.remove()
    pred = buf.pop()
    absdiff = (y - pred).abs()
    l1 = (absdiff * (~pad).unsqueeze(-1)).mean()
    remaining = (absdiff * (~joint).unsqueeze(-1)).mean()
    if method == "error_only":
        # Preserve the upstream latent KL term and average over the same fixed tensor size.
        loss = loss - l1 + remaining
    guard = joint if method != "ordinary" else pad
    direct = (absdiff * (~guard).unsqueeze(-1)).mean()
    assert torch.allclose(
        loss.detach(), direct.detach() + net.config.kl_weight * meta["kld_loss"], atol=1e-6
    )
    loss.backward()
    dg = y.grad.detach()
    mask = pad if check_pad else h
    grad = torch.cat([v.grad.flatten() for v in net.parameters() if v.grad is not None])
    assert grad.isfinite().all()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=1e-4, foreach=False)
    opt.step()
    net.zero_grad(set_to_none=True)
    del opt
    out = net.predict_action_chunk({k: test[k] for k in (STATE, CAM)})
    err = (out - test["action"]).abs()
    assert not test["action_is_pad"].any()
    summary = dict(
        loss=float(loss.detach()),
        error=float(direct.detach()),
        kl=float(meta["kld_loss"]),
        changed_target_gradient_norm=float(dg[mask].norm()),
        grad_norm=float(grad.norm()),
        nonzero_changed_positions=int((dg[mask].abs().sum(-1) > 0).sum()),
        heldout_mae=float(err.mean()),
        heldout_first_mae=float(err[:, 0].mean()),
    )
    return summary, pred.detach()[~joint].clone(), grad, out


def pair(net, original, b, h, test, method, seed, check_pad=False):
    net.load_state_dict(original)
    s0, p0, g0, y0 = trial(net, b, h, test, method, False, seed, check_pad)
    net.load_state_dict(original)
    s1, p1, g1, y1 = trial(net, b, h, test, method, True, seed, check_pad)
    result = dict(
        original=s0,
        substitution=s1,
        max_training_output_change_on_kept_commands=float((p0 - p1).abs().max()),
        relative_grad_change=float((g1 - g0).norm() / g0.norm()),
        max_heldout_change_after_one_update=float((y0 - y1).abs().max()),
        mean_heldout_change_after_one_update=float((y0 - y1).abs().mean()),
    )
    print(
        method,
        seed,
        check_pad,
        result["relative_grad_change"],
        result["mean_heldout_change_after_one_update"],
        flush=True,
    )
    return result


def run(root, model, out):
    torch.set_num_threads(2)
    ref = Reference(root)
    ds = load(root)
    net, pre, stats = policy(model)
    original = {k: v.detach().clone() for k, v in net.state_dict().items()}
    # Five held-out attempts from different media files. No optimization uses their targets.
    hold_ids = [0, 57, 77, 89, 91]
    assert ref.file[hold_ids].tolist() == [0, 6, 7, 9, 10]
    t, h_test = take(ds, ref, [(e, 60) for e in hold_ids])
    assert not h_test.any()
    test = process(t, pre, stats)
    y = net.predict_action_chunk({k: test[k] for k in (STATE, CAM)})
    result = {
        "probe_episodes": list(ref.switches),
        "test_episodes": hold_ids,
        "test_start": 60,
        "unmodified_test_mae": float((y - test["action"]).abs().mean()),
    }
    batch, h = take(ds, ref, [(e, i - 50) for e, i in ref.switches.items()])
    assert not batch["is_intervention"].any() and h.sum() == 250
    m = process(batch, pre, stats)
    result["params"] = sum(p.numel() for p in net.parameters())
    result["flag_survives_processor"] = "is_intervention" in pre(batch)
    result["valid_human_targets"] = int(h.sum())
    result["valid_human_targets_changed"] = int(
        (((m["action"] - m["action"][:, 49:50]).abs().sum(2) > 0) & h).sum()
    )
    print("starting comparisons", flush=True)
    result["fixed_checkpoint_stats"] = {}
    for method in ["ordinary", "error_only", "both"]:
        result["fixed_checkpoint_stats"][method] = pair(net, original, m, h, test, method, 1000)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    # Real padding-only mutation on two truncated, unassisted examples.
    end, hp = take(ds, ref, [(e, int(ref.ends[e] - ref.ends[e - 1]) - 30) for e in (17, 19)])
    assert not hp.any() and end["action_is_pad"].sum() == 140
    result["padding_control"] = pair(
        net, original, process(end, pre, stats), hp, test, "ordinary", 1000, True
    )
    # Version 0.4.4 training also supports a dataset stats override.
    pre2, _ = make_act_pre_post_processors(net.config, ds.meta.stats)
    t2 = process(t, pre2, ds.meta.stats)
    m2 = process(batch, pre2, ds.meta.stats)
    result["fixed_dataset_stats"] = {}
    for method in ["ordinary", "error_only", "both"]:
        result["fixed_dataset_stats"][method] = pair(net, original, m2, h, t2, method, 1001)
    Path(out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
