"""Compare the fine-tune's saved processor with data-wide and selected-only scales."""

from pathlib import Path
import argparse, hashlib, json, urllib.request
import numpy as np
from safetensors.numpy import load_file
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
URL = "https://huggingface.co/TakuyaHiraoka/act_so101_pick_diverse_objects_reinforce/resolve/c15297abaf2c152e7fd965322b55a6621aaf4858/policy_preprocessor_step_3_normalizer_processor.safetensors"


def analyze(root, base, fine):
    stored = json.loads((root / "meta/stats.json").read_text())
    ft = load_file(fine)
    pretrained = load_file(str(next(base.glob("*normalizer_processor*.safetensors"))))
    table = pq.read_table(sorted((root / "data").rglob("*.parquet")))
    ok = np.isin(
        table["episode_index"].to_numpy(),
        json.loads((HERE / "selection_result.json").read_text())["selected"],
    )
    human = table["is_intervention"].to_numpy().reshape(-1).astype(bool)
    out = {"source": URL, "sha256": hashlib.sha256(fine.read_bytes()).hexdigest()}
    for key in ["action", "observation.state", "observation.images.wrist"]:

        def same(stats):
            return all(np.array_equal(ft[key + "." + j], stats[j]) for j in ["mean", "std"])

        result = dict(
            saved_mean_std_match_dataset_float32=same(
                {j: np.asarray(stored[key][j], np.float32) for j in ["mean", "std"]}
            ),
            saved_mean_std_match_base=same({j: pretrained[key + "." + j] for j in ["mean", "std"]}),
        )
        if key != "observation.images.wrist":
            x = np.asarray(table[key].to_pylist(), np.float64)

            def norm(rows):
                return (x[ok & ~human] - x[rows].mean(0)) / (x[rows].std(0) + 1e-8)

            y = norm(ok & ~human)
            for name, mask in [
                ("all", np.ones(len(ok), bool)),
                ("successful", ok),
                ("successful_without_human", ok & ~human),
            ]:
                result[name] = dict(
                    n=int(mask.sum()),
                    max_mean_diff_from_saved=float(np.abs(ft[key + ".mean"] - x[mask].mean(0)).max()),
                    max_std_diff_from_saved=float(np.abs(ft[key + ".std"] - x[mask].std(0)).max()),
                    average_change_vs_policy_only_scaling=float(np.abs(norm(mask) - y).mean()),
                )
        out[key] = result
    out["stored_count_action"] = int(ft["action.count"].item()) if "action.count" in ft else None
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["root", "base", "fine"]:
        p.add_argument(k, type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.fetch and not a.fine.exists():
        a.fine.write_bytes(urllib.request.urlopen(URL, timeout=40).read())
    pin = HERE / "results/scales.json"
    if (
        pin.exists()
        and hashlib.sha256(a.fine.read_bytes()).hexdigest() != json.loads(pin.read_text())["sha256"]
    ):
        raise ValueError("Processor mismatch")
    print(json.dumps(analyze(a.root, a.base, a.fine), indent=2))
