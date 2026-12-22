"""Frozen CPU encoders. Use weights.py once to fetch the pinned files."""

import numpy as np
import torch
from PIL import Image

from .weights import CACHE, verify


def _checked_model(factory, path):
    from safetensors import safe_open

    model, info = factory.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Loading failed: {key}={info[key]}")
    # The original TinyCLIP release includes two redundant integer buffers.
    with safe_open(path / "model.safetensors", framework="pt") as source:
        for key in info["unexpected_keys"]:
            if path.name != "tinyclip" or key not in (
                "text_model.embeddings.position_ids",
                "vision_model.embeddings.position_ids",
            ):
                raise ValueError(f"Unexpected weight: {key}")
            a = source.get_tensor(key)
            if not torch.equal(a, torch.arange(a.numel()).reshape_as(a)):
                raise ValueError(f"Unexpected indices: {key}")
    return model


def _normalize(x):
    norm = x.float().norm(dim=1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Invalid feature vector")
    return (x.float() / norm).cpu().numpy()


def _image(x):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.uint8
        or x.ndim != 3
        or x.shape[-1] != 3
    ):
        raise ValueError("Expected uint8 RGB images in HWC layout.")
    return Image.fromarray(np.ascontiguousarray(x))


class Encoder:
    """Use one model at a time. Both methods return unit-length float32 rows."""

    def __init__(self, name, folder=CACHE):
        self.name = name
        path = verify(name, folder)
        if name == "mobilenet":
            from torchvision.models import (
                MobileNet_V3_Small_Weights,
                mobilenet_v3_small,
            )

            model = mobilenet_v3_small(weights=None)
            params = torch.load(
                path / "weights.pth", map_location="cpu", weights_only=True
            )
            model.load_state_dict(params, strict=True)
            self.full_parameters = sum(p.numel() for p in model.parameters())
            model.classifier = torch.nn.Identity()
            self.processor = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
        else:
            if name == "tinyclip":
                from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

                model = _checked_model(CLIPModel, path)
                self.processor = CLIPImageProcessor.from_pretrained(
                    path, local_files_only=True
                )
                self.tokenizer = CLIPTokenizer.from_pretrained(
                    path, local_files_only=True
                )
            elif name == "dinov2":
                from transformers import BitImageProcessor, Dinov2Model

                model = _checked_model(Dinov2Model, path)
                self.processor = BitImageProcessor.from_pretrained(
                    path, local_files_only=True
                )
            else:
                raise ValueError("Unknown encoder")
            self.full_parameters = sum(p.numel() for p in model.parameters())
        self.model = model.cpu().eval().requires_grad_(False)

    @torch.inference_mode()
    def images(self, images, batch_size=8):
        if type(batch_size) is not int or batch_size <= 0 or not len(images):
            raise ValueError(
                "Expected a nonempty image sequence and positive batch size."
            )
        out = []
        for i in range(0, len(images), batch_size):
            batch = [_image(a) for a in images[i : i + batch_size]]
            if self.name == "mobilenet":
                x = self.model(torch.stack([self.processor(img) for img in batch]))
            else:
                pixels = self.processor(images=batch, return_tensors="pt").pixel_values
                if self.name == "tinyclip":
                    x = self.model.get_image_features(pixel_values=pixels).pooler_output
                else:
                    x = self.model(pixel_values=pixels).pooler_output
            out.append(_normalize(x))
        return np.concatenate(out, axis=0)

    @torch.inference_mode()
    def text(self, prompts):
        if self.name != "tinyclip":
            raise ValueError("Text embeddings require tinyclip.")
        if (
            isinstance(prompts, str)
            or not len(prompts)
            or not all(isinstance(p, str) and p.strip() for p in prompts)
        ):
            raise ValueError("Expected a nonempty sequence of prompts.")
        batch = self.tokenizer(list(prompts), padding=True, return_tensors="pt")
        if (
            batch.input_ids.shape[1]
            > self.model.config.text_config.max_position_embeddings
        ):
            raise ValueError("A prompt exceeds the model's token limit.")
        return _normalize(self.model.get_text_features(**batch).pooler_output)
