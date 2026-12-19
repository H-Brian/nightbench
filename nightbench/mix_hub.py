"""Resolve local dataset roots or pinned public Hugging Face revisions."""

import re
from pathlib import Path

_FILES = [
    "meta/info.json",
    "meta/tasks.jsonl",
    "meta/episodes/*.parquet",
    "meta/episodes/**/*.parquet",
    "data/*.parquet",
    "data/**/*.parquet",
]
_COMPONENT = r"\w(?:[\w.-]{0,94}\w)?"
_HUB = re.compile(
    rf"hf://datasets/({_COMPONENT}/{_COMPONENT})@([a-fA-F0-9]{{40}})", re.ASCII
)


def resolve(spec: str) -> tuple[Path, str | None]:
    """Return a dataset directory and its reportable public reference, if any."""
    if not spec:
        raise ValueError("Expected a local dataset directory or a pinned Hub reference")
    if not spec.startswith("hf:") and "://" not in spec:
        return Path(spec), None
    match = _HUB.fullmatch(spec)
    if not match or ".." in spec or "--" in spec or match[1].endswith(".git"):
        raise ValueError(
            "Use hf://datasets/OWNER/REPO@REVISION with a full 40-digit hexadecimal commit ID"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ValueError(
            "Install Hub support with python -m pip install '.[hub]'"
        ) from None
    try:
        root = snapshot_download(
            repo_id=match[1],
            repo_type="dataset",
            revision=match[2].lower(),
            token=False,
            allow_patterns=_FILES,
        )
    except ImportError:
        raise ValueError(
            "Missing a Hub transport dependency. Check your proxy setup or use a local directory."
        ) from None
    except Exception:  # noqa: BLE001
        # Different Hub clients raise different network errors. Avoid echoing
        # request URLs, headers or cache locations in a shareable error.
        raise ValueError(
            f"Could not load {spec}. Check public access, revision and network, "
            "or use a local dataset directory."
        ) from None
    return Path(root), spec
