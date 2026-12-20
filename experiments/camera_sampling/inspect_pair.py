"""Read-only camera order hint for two synchronized local MP4 clips."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

SIZES = {1: (1, 1), 12: (3, 4), 192: (12, 16), 307200: (480, 640)}
SCHEDULES = (3, 5, 9)


def samples(n, count):
    """Evenly spaced instants from 10% through 90%, rounded down to frames."""
    if count not in (2, *SCHEDULES) or n < 10:
        raise ValueError("Need at least 10 video frames and a supported schedule")
    return [n * (count - 1 + 8 * i) // (10 * (count - 1)) for i in range(count)]


def grid(rgb, pixels=192):
    import numpy as np

    ny, nx = SIZES[pixels]
    h, w = rgb.shape[:2]
    if h < ny or w < nx or rgb.shape[2:] != (3,):
        raise ValueError("Need an RGB image at least as large as the sample grid")
    yy = (2 * np.arange(ny) + 1) * h // (2 * ny)
    xx = (2 * np.arange(nx) + 1) * w // (2 * nx)
    return rgb[yy[:, None], xx, :]


def motion(images, indices):
    """Median of consecutive mean absolute differences over all sampled RGB channels."""
    import numpy as np

    distances = []
    for i, j in zip(indices, indices[1:]):
        # Promote first. Unsigned 8-bit subtraction would wrap around.
        diff = np.subtract(images[i], images[j], dtype=np.int16)
        distances.append(float(np.abs(diff).mean()))
    return median(distances)


def vote(a, b):
    if not all(math.isfinite(x) and 0 <= x <= 255 for x in (a, b)):
        raise ValueError("Invalid motion score")
    if a == b:
        return "uncertain"
    return "keep" if a > b else "inspect"


def decide(pairs):
    if set(pairs) != set(SCHEDULES):
        raise ValueError("Need scores for three, five and nine frames")
    votes = {vote(*pair) for pair in pairs.values()}
    return votes.pop() if len(votes) == 1 else "uncertain"


def read_clip(path):
    import av

    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a local MP4 file")
    with path.open("rb") as src, av.open(
        src, format="mp4", options={"protocol_whitelist": "file"}
    ) as video:
        if len(video.streams.video) != 1:
            raise ValueError("Each clip must have one video stream")
        stream = video.streams.video[0]
        n, fps = stream.frames, stream.average_rate
        if not fps or fps <= 0 or n < 10:
            raise ValueError("Need MP4 frame count, frame rate and at least 10 frames")
        wanted = set(samples(n, 9))
        images = {}
        decoded = 0
        for i, frame in enumerate(video.decode(stream)):
            if frame.pts is None:
                raise ValueError("Missing presentation timestamp")
            elapsed = (frame.pts - (stream.start_time or 0)) * stream.time_base
            if abs(elapsed * fps - i) > 0.01:
                raise ValueError("Irregular timestamps. Check alignment manually.")
            if i in wanted:
                images[i] = grid(frame.to_ndarray(format="rgb24"))
            decoded += 1
        if decoded != n or set(images) != wanted:
            raise ValueError("Incomplete video or unexpected frame count")
    return (n, fps), {k: motion(images, samples(n, k)) for k in SCHEDULES}


def inspect(wrist, external):
    clock_a, a = read_clip(wrist)
    clock_b, b = read_clip(external)
    if clock_a != clock_b:
        raise ValueError("Camera clips must have the same frame rate and frame count")
    pairs = {k: [a[k], b[k]] for k in SCHEDULES}
    return {
        "hint": {
            "keep": "Motion agrees with the supplied order.",
            "inspect": "Possible reversal. Inspect the camera labels.",
            "uncertain": "Uncertain. Compare the two videos manually.",
        }[decide(pairs)],
        "motion_scores_wrist_then_external": pairs,
        "limit": "Check the views visually. Motion alone cannot verify wiring or task success.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrist", type=Path, help="Presumed wrist clip")
    parser.add_argument("external", type=Path, help="Presumed fixed-camera clip")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.wrist, args.external), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
