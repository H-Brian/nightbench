"""Read-only MEAN_STD sensitivity probe. Does not load policy code or command a robot."""

import csv
import json
import math
from pathlib import Path

STATE = "observation.state"


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number for {label}")
    return float(value)


def _read(path):
    with path.open("rb") as f:
        data = f.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("Expected a small statistics or processor file (8 MB limit)")
    return data


def _object(value):
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def _processor(path, obj):
    steps = obj.get("steps")
    if not isinstance(steps, list):
        raise TypeError("Expected a LeRobot processor with steps")
    matches = [
        s for s in steps if _object(s).get("registry_name") == "normalizer_processor"
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one normalizer_processor")
    step = matches[0]
    config = _object(step["config"])
    if _object(config["norm_map"]).get("STATE") != "MEAN_STD":
        raise ValueError("Only STATE MEAN_STD is supported")
    selected = config.get("normalize_observation_keys")
    if selected is not None and (
        not isinstance(selected, list) or STATE not in selected
    ):
        raise ValueError("Processor excludes observation.state")
    feature = _object(_object(config["features"])[STATE])
    if feature.get("type") != "STATE":
        raise ValueError("Expected STATE feature")
    eps = _number(config["eps"], "processor epsilon")
    if eps <= 0:
        raise ValueError("Expected positive epsilon")
    name = step["state_file"]
    if (
        not isinstance(name, str)
        or "/" in name
        or "\\" in name
        or not name.endswith(".safetensors")
        or Path(name).name != name
    ):
        raise ValueError("Expected a sibling .safetensors file")
    tensor_path = path.with_name(name)
    if tensor_path.is_symlink() or not tensor_path.is_file():
        raise ValueError(
            "Expected a regular sibling processor file. Copy linked files first"
        )
    try:
        from safetensors import SafetensorError
        from safetensors.numpy import load
    except ImportError as exc:
        raise ValueError(
            'Install processor support with pip install ".[processor]"'
        ) from exc
    try:
        arrays = load(_read(tensor_path))
    except SafetensorError as exc:
        raise ValueError("Invalid processor tensors") from exc
    stats = {
        key: arrays[f"{STATE}.{key}"].tolist()
        for key in ("mean", "std", "min", "max")
        if f"{STATE}.{key}" in arrays
    }
    if not isinstance(stats.get("std"), list) or feature.get("shape") != [
        len(stats["std"])
    ]:
        raise ValueError("Processor state shape and statistics disagree")
    if "mean" not in stats:
        raise ValueError("Saved processor has no observation.state.mean")
    return stats, eps, "processor", None


def _source(path):
    if path.is_dir():
        policy = path / "policy_preprocessor.json"
        if policy.exists() and (path / "meta/stats.json").exists():
            raise ValueError("Both inputs exist. Select one JSON file explicitly")
        path = policy if policy.exists() else path / "meta/stats.json"
    obj = _object(json.loads(_read(path)))
    if "steps" in obj:
        return _processor(path, obj)
    names = None
    info = path.with_name("info.json")
    if info.exists() and path.name == "stats.json":
        features = _object(_object(json.loads(_read(info)))["features"])
        names = _object(features[STATE]).get("names")
    return _object(obj[STATE]), 1e-8, "dataset", names


def _trace(path, size):
    # Index headers make subsets explicit. A constant offset has zero peak-to-peak
    # variation, so measure distance to the training mean separately.
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        valid = {str(i) for i in range(size)}
        if (
            not header
            or len(set(header)) != len(header)
            or any(x not in valid for x in header)
        ):
            raise ValueError(f"Use unique CSV headers from 0 to {size - 1}")
        low, high = [math.inf] * len(header), [-math.inf] * len(header)
        count = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"Wrong number of readings on CSV line {reader.line_num}"
                )
            for i, raw in enumerate(row):
                value = _number(float(raw), "trace reading")
                low[i], high[i] = min(value, low[i]), max(value, high[i])
            count += 1
    if not count:
        raise ValueError("No readings in CSV")
    return {int(key): (a, b) for key, a, b in zip(header, low, high)}, count


def assess(source, *, delta=None, trace=None, limit=None):
    """Estimate normalized change, or measure peak distance from the training mean."""
    if (trace is None) == (delta is None):
        raise ValueError("Supply either a delta or a trace")
    if delta is not None and _number(delta, "delta") < 0:
        raise ValueError("Use a nonnegative delta")
    if limit is not None and _number(limit, "limit") < 0:
        raise ValueError("Use a nonnegative limit")
    stats, eps, origin, names = _source(Path(source))
    if not isinstance(stats.get("std"), list) or not stats["std"]:
        raise ValueError("Expected a nonempty observation.state.std vector")
    size = len(stats["std"])
    if names is not None and (
        not isinstance(names, list)
        or len(names) != size
        or not all(isinstance(n, str) for n in names)
    ):
        raise ValueError("Expected one name per state in info.json")
    if ("min" in stats) != ("max" in stats):
        raise ValueError("Supply both lower and upper bounds or neither")
    if trace is not None and "mean" not in stats:
        raise ValueError("A trace requires observation.state.mean")
    for key in ("std", "min", "max", "mean"):
        if key in stats:
            values = stats[key]
            if not isinstance(values, list) or len(values) != size:
                raise ValueError(f"Unexpected state {key} shape")
            for value in values:
                _number(value, key)
    readings, count = {}, 0
    if trace is not None:
        try:
            readings, count = _trace(trace, size)
        except csv.Error as exc:
            raise ValueError("Invalid trace CSV") from exc
    rows = []
    for i, std in enumerate(stats["std"]):
        if std < 0:
            raise ValueError("Negative standard deviation")
        equal = None
        if "min" in stats:
            a, b = stats["min"][i], stats["max"][i]
            if a > b:
                raise ValueError("Reversed state bounds")
            equal = a == b
        if trace is not None and i not in readings:
            continue
        distance = delta
        span = None
        scale = _number(std + eps, "normalization scale")
        if trace is not None:
            lo, hi = readings[i]
            mean = stats["mean"][i]
            distance = max(abs(lo - mean), abs(hi - mean))
            span = _number((hi - lo) / scale, "normalized span")
        rows.append(
            {
                "index": i,
                "name": names[i] if names else None,
                "std": std,
                "equal_bounds": equal,
                "raw_distance": distance,
                "magnitude": _number(distance / scale, "normalized magnitude"),
                "normalized_span": span,
            }
        )
    return {
        "source": origin,
        "assumed_mode": origin == "dataset",
        "mode": "MEAN_STD",
        "epsilon": eps,
        "dimensions": size,
        "samples": count,
        "limit": limit,
        "metric": "peak_absolute_z" if count else "hypothetical_absolute_change",
        "above_limit": None
        if limit is None
        else [r["index"] for r in rows if r["magnitude"] > limit],
        "channels": rows,
    }


def describe(report):
    source = (
        "Saved processor"
        if report["source"] == "processor"
        else "Dataset estimate, assuming"
    )
    message = f"{source} MEAN_STD, epsilon {report['epsilon']:g}"
    metric = (
        f"Peak distance from training mean over {report['samples']} readings"
        if report["samples"]
        else "Hypothetical change in each channel's own units"
    )
    lines = [
        message,
        metric,
        "Index   Raw distance   Normalized   Std           Channel",
    ]
    for r in sorted(report["channels"], key=lambda x: -x["magnitude"]):
        label = json.dumps(r["name"]) if r["name"] else ""
        if r["equal_bounds"]:
            label += " [equal min/max]"
        if r["normalized_span"] is not None:
            label += f" [normalized span {r['normalized_span']:.5g}]"
        lines.append(
            f"{r['index']:5}   {r['raw_distance']:12.5g}   {r['magnitude']:10.5g}   {r['std']:<12.5g}  {label}"
        )
    if report["limit"] is not None:
        lines.append(f"Indices above {report['limit']:g} = {report['above_limit']}")
    lines.append(
        "Input sensitivity only. Check units, channel order and whether these readings can change."
    )
    return "\n".join(lines)
