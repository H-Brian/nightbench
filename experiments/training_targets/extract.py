"""Project full-resolution camera and state examples into frozen ACT decoder features."""

import sys
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader, Subset
from rollouts import Reference, load, STATE, CAM, H
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from safetensors.torch import load_file, save_file


def policy(folder):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["type"] == "act" and cfg["use_vae"] and cfg["chunk_size"] == H and cfg["kl_weight"] == 10
    fields = {
        k: {n: PolicyFeature(FeatureType(v["type"]), tuple(v["shape"])) for n, v in cfg[k].items()}
        for k in ("input_features", "output_features")
    }
    config = ACTConfig(**fields, device="cpu", push_to_hub=False, pretrained_backbone_weights=None)
    for k in (
        "chunk_size",
        "n_action_steps",
        "vision_backbone",
        "dim_model",
        "n_heads",
        "dim_feedforward",
        "n_encoder_layers",
        "n_decoder_layers",
        "latent_dim",
        "n_vae_encoder_layers",
        "use_vae",
        "dropout",
        "kl_weight",
        "normalization_mapping",
    ):
        assert getattr(config, k) == cfg[k], k
    assert config.action_delta_indices == list(range(H))
    net = ACTPolicy(config)
    net.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    net.eval()
    stats = load_file(str(next(folder.glob("*normalizer_processor*.safetensors"))))
    subset = {k: {j: stats[k + "." + j] for j in ("mean", "std")} for k in ("action", STATE, CAM)}
    pre, _ = make_act_pre_post_processors(config, subset)
    return net, pre, subset


def process(b, pre, stats):
    d = pre(b)
    for key in ("action", STATE, CAM):
        mean, std = [torch.as_tensor(stats[key][z], dtype=torch.float32) for z in ("mean", "std")]
        assert torch.allclose(d[key], (b[key] - mean) / (std + 1e-8), atol=1e-6)
    assert "is_intervention" not in d and torch.equal(d["action_is_pad"], b["action_is_pad"])
    return {k: d[k] for k in (STATE, CAM, "action", "action_is_pad")}


def extract(root, folder, out):
    torch.set_num_threads(3)
    ref = Reference(root)
    ds = load(root, extras=True)
    idx = torch.where(ref.frame[ref.indices] % 30 == 0)[0].tolist()
    print("examples", len(idx), flush=True)
    loader = DataLoader(Subset(ds, idx), batch_size=4, shuffle=False, num_workers=0)
    net, pre, stats = policy(folder)
    print("loaded", sum(p.numel() for p in net.parameters()), flush=True)
    inputs = []
    hook = net.model.action_head.register_forward_pre_hook(
        lambda mod, args: inputs.append(args[0].detach().clone())
    )
    parts = []
    with torch.no_grad():
        for i, b in enumerate(loader):
            human = ref.check(b)
            assert b[CAM].shape[1:] == (3, 480, 640)
            d = process(b, pre, stats)
            pred = net.predict_action_chunk({k: d[k] for k in (STATE, CAM)})
            x = inputs.pop()
            assert not inputs and torch.equal(
                torch.nn.functional.linear(x, net.model.action_head.weight, net.model.action_head.bias),
                pred,
            )
            ep = b["episode_index"].flatten()
            parts.append(
                dict(
                    x=x,
                    y=d["action"],
                    human=human,
                    valid=~b["action_is_pad"],
                    ep=ep,
                    file=ref.file[ep],
                    pos=b["frame_index"].flatten(),
                    state=b[STATE],
                )
            )
            if i % 20 == 0:
                print("batch", i, flush=True)
    hook.remove()
    data = {k: torch.cat([v[k] for v in parts]).contiguous() for k in parts[0]}
    data.update({k: v.contiguous() for k, v in net.model.action_head.state_dict().items()})
    data["scale"] = stats["action"]["std"].flatten().contiguous()
    data["mean"] = stats["action"]["mean"].flatten().contiguous()
    assert data["x"].shape == (len(idx), 100, 512)
    save_file(data, out)
    print("cache ready", flush=True)


if __name__ == "__main__":
    extract(*sys.argv[1:])
