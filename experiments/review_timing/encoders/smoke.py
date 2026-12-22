"""Tests require previously verified model files. They do not fetch inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import Encoder


class LocalInference(unittest.TestCase):
    def test_modified_file_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mobilenet" / "weights.pth"
            p.parent.mkdir()
            p.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Unexpected local source"):
                Encoder("mobilenet", tmp)

    def test_features(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(70)
        images = [
            rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            for height, width in [(80, 90), (130, 76), (32, 32)]
        ]
        for name, count, dim in [
            ("tinyclip", 23446017, 512),
            ("dinov2", 22056576, 384),
            ("mobilenet", 2542856, 576),
        ]:
            with self.subTest(model=name):
                enc = Encoder(name)
                self.assertEqual(enc.full_parameters, count)
                self.assertFalse(enc.model.training)
                self.assertFalse(any(p.requires_grad for p in enc.model.parameters()))
                features = enc.images(images)
                self.assertEqual(features.shape, (3, dim))
                self.assertEqual(features.dtype, np.float32)
                np.testing.assert_allclose(
                    np.linalg.norm(features, axis=1), 1, atol=1e-5
                )
                np.testing.assert_allclose(
                    enc.images(images[::-1], batch_size=1), features[::-1], atol=2e-5
                )
                with self.assertRaises(ValueError):
                    enc.images([images[0].astype(float)])
                with self.assertRaises(ValueError):
                    enc.images(images, batch_size=0)
                if name == "tinyclip":
                    prompts = ["Pick red.", "The bowl is empty."]
                    vectors = enc.text(prompts)
                    self.assertEqual(vectors.shape, (2, dim))
                    np.testing.assert_allclose(
                        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
                    )
                    # Reconstruct the actual model's image-to-text logits.
                    from PIL import Image

                    inputs = enc.processor(
                        images=[Image.fromarray(a) for a in images],
                        return_tensors="pt",
                    )
                    tokens = enc.tokenizer(prompts, padding=True, return_tensors="pt")
                    with torch.inference_mode():
                        direct = enc.model(**inputs, **tokens).logits_per_image.numpy()
                    scale = float(enc.model.logit_scale.exp())
                    np.testing.assert_allclose(
                        (features @ vectors.T) * scale, direct, atol=1e-4
                    )
                else:
                    with self.assertRaises(ValueError):
                        enc.text(["Pick red."])
                del enc


if __name__ == "__main__":
    unittest.main(verbosity=2)
