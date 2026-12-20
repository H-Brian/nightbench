"""Offline ACT inference on a fixed camera set. Loads only safetensors."""

import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.modeling_act import ACTConfig, ACTPolicy
from safetensors.torch import load_file


def read_processor(root, kind, expected):
    steps = json.loads((root / f"policy_{kind}processor.json").read_bytes())["steps"]
    matches = [s for s in steps if s["registry_name"] == expected]
    if len(matches) != 1:
        raise ValueError("Expected a single normalization step")
    for step in steps:
        key = step["registry_name"]
        if key not in {
            expected,
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
        }:
            raise ValueError(f"Unsupported processor {key}")
        if key == "rename_observations_processor" and step["config"].get("rename_map"):
            raise ValueError("Cannot infer renamed input order")
    step = matches[0]
    config = step["config"]
    if config.get("normalize_observation_keys") is not None:
        raise ValueError("Selective normalization needs a separate adapter")
    keys = ["STATE", "VISUAL"] if kind == "pre" else ["ACTION"]
    if any(config["norm_map"][k] != "MEAN_STD" for k in keys):
        raise ValueError("Only MEAN_STD normalization supported")
    filename = step["state_file"]
    if Path(filename).name != filename or not filename.endswith(".safetensors"):
        raise ValueError("Unexpected stats path")
    return load_file(root / filename), config["eps"]


class _SameView(torch.nn.Module):
    """All variants share each camera. Compute its visual backbone once."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, image):
        if image.stride(0) != 0 and len(image) > 1:
            raise ValueError("Expected a shared view")
        result = self.backbone(image[:1])
        return {k: x.expand(len(image), -1, -1, -1) for k, x in result.items()}


def _no_attention_maps(module, args, kwargs):
    return args, dict(kwargs, need_weights=False)


class Replay:
    def __init__(self, root):
        root = Path(root)
        cfg = json.loads((root / "config.json").read_bytes())
        if cfg.pop("type") != "act" or cfg.get("n_obs_steps") != 1:
            raise ValueError("Expected single observation ACT")
        for k in ["input_features", "output_features"]:
            cfg[k] = {
                n: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
                for n, v in cfg[k].items()
            }
        cfg["normalization_mapping"] = {
            k: NormalizationMode(v) for k, v in cfg["normalization_mapping"].items()
        }
        cfg.update(device="cpu", push_to_hub=False, pretrained_backbone_weights=None)
        self.policy = ACTPolicy(ACTConfig(**cfg)).eval()
        self.policy.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        self.cameras = self.policy.config.image_features
        self.stats, self.eps = read_processor(root, "pre", "normalizer_processor")
        self.output, _ = read_processor(root, "post", "unnormalizer_processor")
        self.sigma = self.output["action.std"].numpy()
        self.mean = self.output["action.mean"].numpy()

    def normalize(self, key, x):
        return (x - self.stats[key + ".mean"]) / (self.stats[key + ".std"] + self.eps)

    @torch.inference_mode()
    def predict(self, states, images):
        """One fresh forward pass per batch, with identical image values in each row."""
        if set(images) != set(self.cameras):
            raise ValueError("Missing or extra camera")
        state = torch.as_tensor(states, dtype=torch.float32)
        if (
            state.ndim != 2
            or state.shape[1:] != self.policy.config.robot_state_feature.shape
            or not torch.isfinite(state).all()
        ):
            raise ValueError("State must be a finite matrix with one input per column")
        batch = {"observation.state": self.normalize("observation.state", state)}
        for key, feat in self.cameras.items():
            arr = images[key]
            if arr.dtype != np.uint8 or arr.ndim != 3:
                raise ValueError("Expected uint8 HWC RGB")
            x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255
            if tuple(x.shape) != tuple(feat.shape):
                raise ValueError("Unexpected image size")
            batch[key] = (
                self.normalize(key, x).unsqueeze(0).expand(len(state), -1, -1, -1)
            )
        if len(state) == 1:
            out = self.policy.predict_action_chunk(batch)
        else:
            backup = self.policy.model.backbone
            hooks = [
                m.register_forward_pre_hook(_no_attention_maps, with_kwargs=True)
                for m in self.policy.modules()
                if isinstance(m, torch.nn.MultiheadAttention)
            ]
            try:
                self.policy.model.backbone = _SameView(backup)
                out = self.policy.predict_action_chunk(batch)
            finally:
                self.policy.model.backbone = backup
                for h in hooks:
                    h.remove()
        if not torch.isfinite(out).all():
            raise ValueError("Invalid output")
        return batch["observation.state"].numpy(), out.numpy()
