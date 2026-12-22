"""Build local features. All scores are offline, read-only with respect to sources."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
C = ROOT / "cache"
PROMPTS = [
    "a blue bowl inside a pink bowl",
    "a pink bowl inside a blue bowl",
    "a pink bowl and a blue bowl side by side",
]
MODELS = ("mobilenet", "tinyclip", "dinov2")


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def region(im, blue):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    ok = (
        ((h >= 95) & (h <= 112) & (s >= 28) & (s <= 140))
        if blue
        else (((h >= 157) | (h <= 6)) & (s >= 18) & (s <= 105))
    )
    mask = ((ok) & (v >= 130)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros(3)
    j = 1 + stats[1:, 4].argmax()
    return np.array([stats[j, 4], *centers[j]])


def geometry(first, last):
    b, p, e, f = [region(x, y) for x in (first, last) for y in (True, False)]
    if min(b[0], p[0]) < 2500:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    blue = e[0] / b[0]
    pink = f[0] / p[0]
    d = np.sqrt(p[0] / np.pi) * 2
    shift = np.linalg.norm(b[1:] - e[1:]) / d
    error = np.linalg.norm(p[1:] - e[1:]) / d
    # Require visible blue, hidden pink, a real move, and proximity to original destination.
    margin = min(blue - 0.50, 0.40 - pink, shift - 0.45, 0.60 - error)
    return [margin, blue, pink, shift, error]


def records(name):
    folder = C / name
    if name == "arm":
        return [r for r in json.loads((folder / "panel.json").read_text())]
    records = []
    for x in json.loads((folder / "labels.json").read_text()):
        if name == "bowls":
            if x["task"] != "Put the blue bowl in the pink bowl.":
                continue
            group = x["policy"].split("_")[0]
            split = "fold"
        else:
            if x["task"] != "Pick a pen." or x["intervention"]:
                continue
            group = x["file_index"]
            split = "ref" if group <= 5 else "test"
        i = x["episode_index"]
        records.append(
            dict(
                idx=i,
                key=f"{name}/{i}",
                y=int(x["success"]),
                task=name,
                group=str(group),
                session=x["session"],
                policy=x["policy"],
                split=split,
                n=x["frames"][-1] + 1,
                failure=x["failure_mode"],
                reset=x["reset_start"] >= 0,
            )
        )
    return records


def main(name):
    from encoders import Encoder

    rows = records(name)
    images = []
    for r in rows:
        f = C / name / f"{r['idx']}.npy"
        im = np.load(f, allow_pickle=False)
        frames = [im[0], im[-1]]
        if name == "bowls":
            frames.append(np.load(f.parent / "early" / f.name, allow_pickle=False))
        r["fingerprint"] = [hashlib.sha256(x.tobytes()).hexdigest() for x in frames]
        images.extend(frames)
    n = len(rows)
    m = len(images) // n
    data = {
        "rows": np.asarray(json.dumps(rows)),
        "rgb": unit(
            [
                cv2.resize(x, (24, 24), interpolation=cv2.INTER_AREA).flatten()
                for x in images
            ]
        ).reshape(n, m, -1),
    }
    if name == "bowls":
        data["color"] = np.array(
            [
                [geometry(images[i * m], images[i * m + j]) for j in [1, 2]]
                for i in range(n)
            ]
        )
    for mod in MODELS:
        model = Encoder(mod)
        data[mod] = model.images(images).reshape(n, m, -1)
        if mod == "tinyclip" and name == "bowls":
            data["text"] = model.text(PROMPTS)
        del model
        print(name, mod, data[mod].shape, flush=True)
    np.savez(C / (name + ".npz"), **data)


if __name__ == "__main__":
    for job in sys.argv[1:] or ["bowls", "pens", "arm"]:
        main(job)
