"""Check only the two pinned configurations. No inference or hardware access."""

import argparse
import json
from pathlib import Path

from fetch import _fetch


def image_inputs(names):
    return {k for k in names if k.startswith("observation.images.")}


def compare(declared, observed, rename):
    mapped = {rename.get(k, k) for k in image_inputs(observed)}
    return sorted(image_inputs(declared) - mapped)


def check(model, data, metadata, download):
    for key, folder in [("model", model), ("dataset", data)]:
        spec = metadata[key]
        prefix = "datasets/" if key == "dataset" else ""
        for name in (
            ["meta/info.json"]
            if key == "dataset"
            else ["config.json", "policy_preprocessor.json"]
        ):
            size, digest = spec["files"][name]
            url = f"https://huggingface.co/{prefix}{spec['repo']}/resolve/{spec['revision']}/{name}"
            _fetch(folder / name, url, size, digest, not download)
    cfg = json.loads((model / "config.json").read_bytes())
    info = json.loads((data / "meta/info.json").read_bytes())
    processor = json.loads((model / "policy_preprocessor.json").read_bytes())["steps"][
        0
    ]
    assert processor["registry_name"] == "rename_observations_processor"
    names = processor["config"]["rename_map"]
    return compare(cfg["input_features"], info["features"], names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("eraser", type=Path)
    parser.add_argument("--download", action="store_true")
    a = parser.parse_args()
    sources = json.loads(Path(__file__).with_name("sources.json").read_bytes())
    ctrl = json.loads(Path(__file__).with_name("control_sources.json").read_bytes())
    cube = check(a.weights, a.weights, sources, a.download)
    eraser = check(
        a.eraser / "smolvla",
        a.eraser / "data",
        dict(model=ctrl["smolvla"], dataset=ctrl["data"]),
        a.download,
    )
    print("Listed views with no matching dataset image after renaming:")
    print("Cube", cube)
    print("Eraser", eraser)
    assert cube == ["observation.images.camera3"] and eraser == []
