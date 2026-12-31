# Local image features

These are three frozen image encoders. They summarize an image as numbers. Cosine similarity is the dot product between two unit vectors. Only TinyCLIP can also embed an instruction.

| Model | Parameters as loaded | Vector size | Standard processing |
|---|---:|---:|---|
| [TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c) | 23,446,017 | 512 | Resize shorter side to 224, center crop to 224, CLIP normalization, projected representation |
| [DINOv2 Small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | 22,056,576 | 384 | Resize shorter side to 256, center crop to 224, ImageNet normalization, class token |
| [MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) | 2,542,856 | 576 | ImageNet V1 transform with shorter side 256 and center crop 224, average pooling before the classifier |

Each image method accepts RGB uint8 arrays. No training or robot connection is involved. Resizing and cropping can hide a target near the image edge, especially in wide views. Comparing full-image pixel rules to these representations tests two different pipelines.

## Reproduce

Run from the directory containing encoders. The first command downloads or checks 194,598,921 bytes, all under cache/models. Everything thereafter works offline.

```sh
python encoders/weights.py
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m encoders.smoke
```

```python
from encoders import Encoder
encoder = Encoder("tinyclip")
visual = encoder.images(images, batch_size=8)
language = encoder.text(["a red cup", "a green cup"])
scores = visual @ language.T
```

The manifest gives immutable URLs and SHA-256 digests. The two Transformers models use local safetensors and built-in model classes. Missing or mismatched weights are rejected. TinyCLIP's two extra position index tensors are checked against sequential IDs. MobileNet uses the official TorchVision ImageNet checkpoint, loads weights only, and checks the full architecture strictly before removing the classifier. The smoke checks cover invalid weights, reference shapes, normalized features, batch order, and agreement with TinyCLIP's direct image-to-text logits on synthetic inputs.

Version snapshot for these modules on Linux CPU with Python 3.12. PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, transformers 5.5.0, tokenizers 0.22.2, Pillow 13.0.0, safetensors 0.6.2, huggingface-hub 1.33.0, and NumPy 2.3.5. The experiments may also need a video decoder and a Parquet reader.
