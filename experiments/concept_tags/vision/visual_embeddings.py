"""Score the terminal and first wrist-camera views on CPU. Inputs are local."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, EmbeddingGemma2Model


def records(p, toy=False):
    data = json.loads((p / "labels.json").read_text())
    if toy:
        rows = [
            r
            for r in data
            if r["task"] == "Pick Chikawa toy." and not r["intervention"]
        ]
        assert len(rows) == 8
        return rows
    rows = [r for r in data if r["task"] == "Pick a pen." and not r["intervention"]]
    assert len(rows) == 88 and len({r["episode_index"] for r in rows}) == 88
    assert all((r["file_index"] < 6) == (r["episode_index"] < 57) for r in rows)
    return rows


@torch.inference_mode()
def compute(
    model_dir,
    frames,
    out,
    anchors=("end", "start"),
    batch_size=4,
    threads=1,
    budget=70,
    selected=None,
):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model, info = EmbeddingGemma2Model.from_pretrained(
        model_dir, local_files_only=True, output_loading_info=True, dtype=torch.bfloat16
    )
    print("Loaded", list(info), flush=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    model.eval()
    for point in anchors:
        recs = records(frames, toy=point.startswith("toy_"))
        if selected is not None:
            recs = [r for r in recs if r["episode_index"] in selected]
            assert [r["episode_index"] for r in recs] == selected
        print(point, flush=True)
        vec = []
        for offset in range(0, len(recs), batch_size):
            batch = recs[offset : offset + batch_size]
            imgs = [
                Image.fromarray(
                    np.load(
                        frames / (str(r["episode_index"]) + ".npy"), allow_pickle=False
                    )[-1 if point.endswith("end") else 0]
                )
                for r in batch
            ]
            x = proc(
                images=[[img] for img in imgs],
                max_soft_tokens=budget,
                return_tensors="pt",
                padding=True,
            )
            assert (
                x["pixel_values"].shape[0] == len(batch)
                and x["input_ids"].shape[0] == len(batch)
                and x["input_ids"].shape[1] <= budget + 10
            )
            if offset == 0:
                print({k: list(v.shape) for k, v in x.items()}, flush=True)
            h = model(**x).last_hidden_state.float()
            mask = x["attention_mask"].unsqueeze(-1)
            u = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
            v = torch.nn.functional.normalize(u, dim=-1)
            assert v.shape == (len(batch), 768) and torch.isfinite(v).all()
            vec.extend(v.numpy())
            print(point, len(vec), flush=True)
            np.save(out / (point + ".npy"), np.asarray(vec), allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("google"))
    parser.add_argument("--frames", type=Path, default=Path("bowlsprep/cache/pens"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--anchors",
        nargs="+",
        default=["end", "start", "toy_end", "toy_start"],
        choices=["end", "start", "toy_end", "toy_start"],
    )
    args = parser.parse_args()
    compute(
        args.model, args.frames, args.out, anchors=args.anchors, threads=args.threads
    )
