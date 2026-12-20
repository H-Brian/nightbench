"""CPU adapter for two pinned two-view checkpoints. Never connects to hardware."""

import inspect
import json

import numpy as np
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from safetensors.torch import load_file

LABEL = "pick up the cube"
KEYS = ["observation.images.camera1", "observation.images.camera2"]


class Policy:
    def __init__(self, root, base, *, recorded=False):
        self.recorded = recorded
        if not __debug__:
            raise RuntimeError("Run with assertions enabled.")
        cfg = json.loads((root / "config.json").read_bytes())
        policy_type = cfg.pop("type")
        assert (
            policy_type == "smolvla"
            and cfg["n_action_steps"] == cfg["chunk_size"] == 50
        )
        assert (
            cfg["empty_cameras"] == 0
            and cfg["max_action_dim"] == 32
            and cfg["num_steps"] == 10
        )
        assert cfg["vlm_model_name"] == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        cfg.update(
            device="cpu",
            use_amp=False,
            pretrained_path=None,
            push_to_hub=False,
            vlm_model_name=str(base.resolve()),
            load_vlm_weights=False,
        )
        for key in ("input_features", "output_features"):
            cfg[key] = {
                k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
                for k, v in cfg[key].items()
            }
        nm = dict(VISUAL="IDENTITY", STATE="MEAN_STD", ACTION="MEAN_STD")
        assert cfg["normalization_mapping"] == nm
        cfg["normalization_mapping"] = {k: NormalizationMode(v) for k, v in nm.items()}
        for k in set(cfg) - set(inspect.signature(SmolVLAConfig).parameters):
            if k == "pretrained_revision" and cfg[k] is None:
                del cfg[k]
                continue
            if k != "action_smoothness_weight" or cfg[k] != 0:
                raise ValueError(k)
            del cfg[k]
        self.model = SmolVLAPolicy(SmolVLAConfig(**cfg))
        print(
            self.model.load_state_dict(
                load_file(root / "model.safetensors"), strict=True
            ),
            flush=True,
        )
        self.model.eval()
        assert list(self.model.config.image_features)[:2] == KEYS
        spec = json.loads((root / "policy_preprocessor.json").read_bytes())["steps"]
        if recorded:
            from recorded import TASK, VIEWS

            label = TASK
            expected = dict(zip(VIEWS, KEYS, strict=True))
            assert spec[2]["registry_name"] == "smolvla_new_line_processor"
            assert list(self.model.config.image_features) == KEYS + [
                "observation.images.camera3"
            ]
        else:
            label = LABEL
            expected = {
                "observation.images.overhead_camera": KEYS[0],
                "observation.images.wrist_camera": KEYS[1],
            }
        assert spec[0]["config"]["rename_map"] == expected
        assert (
            spec[-1]["config"]["norm_map"] == nm
            and spec[3]["config"]["max_length"] == 48
        )
        self.eps = spec[-1]["config"]["eps"]
        self.stats = load_file(root / spec[-1]["state_file"])
        post = load_file(
            root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        )
        stats = json.loads((root / "meta/stats.json").read_bytes())
        for k in ["action", "observation.state"]:
            for n in ["mean", "std"]:
                torch.testing.assert_close(
                    self.stats[k + "." + n],
                    torch.tensor(stats[k][n]),
                    atol=1e-6,
                    rtol=1e-6,
                )
                torch.testing.assert_close(post[k + "." + n], self.stats[k + "." + n])
        tokenizer = self.model.model.vlm_with_expert.processor.tokenizer
        self.lang = tokenizer(
            [label + "\n"],
            padding_side="right",
            padding="max_length",
            max_length=48,
            truncation=True,
            return_tensors="pt",
        )

    @torch.inference_mode()
    def infer(self, scenes, mode, noise):
        n = len(scenes)
        assert noise.shape == (n, 50, 32)
        s = torch.from_numpy(np.stack([o[0] for o in scenes])).float()
        assert s.shape == (n, 6) and torch.isfinite(s).all()
        b = {
            "observation.state": (s - self.stats["observation.state.mean"])
            / (self.stats["observation.state.std"] + self.eps),
            OBS_LANGUAGE_TOKENS: self.lang["input_ids"].expand(n, -1),
            OBS_LANGUAGE_ATTENTION_MASK: self.lang["attention_mask"]
            .bool()
            .expand(n, -1),
        }
        for j, key in enumerate(KEYS):
            images = np.stack([o[1 + j] for o in scenes])
            expected_shape = (480, 640, 3) if self.recorded else (224, 224, 3)
            assert images.dtype == np.uint8 and images.shape[1:] == expected_shape, (
                images.shape
            )
            b[key] = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        self.model.reset()
        third = "observation.images.camera3"
        features = self.model.config.input_features
        assert list(self.model.config.image_features) == KEYS + [third]
        if mode in ("black", "masked", "zero", "masked_white"):
            # Use a square placeholder. Letterboxing a rectangular gray
            # image would add black borders, so it would no longer scale to zero.
            template = b[KEYS[0]]
            if self.recorded:
                template = template.new_empty(n, 3, 256, 256)
            b[third] = torch.full_like(
                template, {"zero": 0.5, "masked_white": 1.0}.get(mode, 0.0)
            )
            if mode in ("masked", "masked_white"):
                b[third + "_padding_mask"] = torch.zeros(n, dtype=torch.bool)
        elif mode not in ("reference", "repeat", "removed"):
            raise ValueError(mode)
        saved = features.pop(third) if mode == "removed" else None
        try:
            images, masks = self.model.prepare_images(b)
            assert all(x.all() for x in masks[:2])
            assert len(images) == len(masks) == 2 + int(third in b)
            if third in b:
                assert torch.all(
                    images[2] == {"zero": 0, "masked_white": 1}.get(mode, -1)
                )
                assert torch.all(masks[2] == (mode not in ("masked", "masked_white")))
            self.trace = dict(
                available=[bool(x[0]) for x in masks],
                last_constant=float(images[2][0, 0, 0, 0]) if third in b else None,
            )
            raw = self.model.predict_action_chunk(b, noise=noise.clone())
        finally:
            if saved is not None:
                features[third] = saved
        assert raw.shape == (n, 50, 6) and torch.isfinite(raw).all()
        return (
            raw * self.stats["action.std"] + self.stats["action.mean"]
        ).numpy(), raw.numpy()
