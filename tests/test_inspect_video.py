"""Generated, local-only videos. Frame indices and camera labels are test inputs."""

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nightbench.inspect_video import check_videos

WRIST = "observation.images.wrist"
FRONT = "observation.images.front"
LAYOUT = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def metadata(keys, lengths):
    info = {
        "features": {k: {"dtype": "video"} for k in keys},
        "video_path": LAYOUT,
        "fps": 20,
    }
    rows = []
    offset = 0
    for i, n in enumerate(lengths):
        row = {"length": n, "episode_index": i}
        for key in keys:
            prefix = f"videos/{key}/"
            row[prefix + "chunk_index"] = row[prefix + "file_index"] = 0
            row[prefix + "from_timestamp"] = offset / 20
            row[prefix + "to_timestamp"] = (offset + n) / 20
        rows.append(row)
        offset += n
    return info, rows


class VideoSelection(unittest.TestCase):
    def test_without_decoder(self):
        info, rows = metadata([WRIST], [10] * 5)
        with patch.dict(sys.modules, {"av": None}):
            order, repeats = check_videos(Path("."), info, rows[::-1])
        self.assertEqual(
            [order["id"], repeats["id"]], ["camera_order", "repeated_frames"]
        )
        self.assertEqual([order["status"], repeats["status"]], ["skipped", "skipped"])
        self.assertEqual(repeats["details"]["sampled_episodes"], [0, 2, 4])

    def test_limits_and_nonlocal_metadata(self):
        info, rows = metadata([WRIST], [11])
        for n in (0, True, 33):
            self.assertEqual(
                check_videos(Path("."), info, rows, sample=n)[0]["status"], "error"
            )
        for bad in ("../sibling", "https://example.invalid", "file:/tmp"):
            source = metadata([bad], [10])
            self.assertEqual(check_videos(Path("."), *source)[1]["status"], "error")
        info["video_path"] = "../bad/{video_key}.mp4"
        self.assertEqual(check_videos(Path("."), info, rows)[1]["status"], "error")


@unittest.skipUnless(find_spec("av"), "PyAV is optional")
class LocalClips(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "dataset"

    def write(self, key, values, *, jitter=False):
        import av

        path = self.root / LAYOUT.format(video_key=key, chunk_index=0, file_index=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=20)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            if jitter:
                stream.codec_context.time_base = Fraction(1, 4000)
            for i, value in enumerate(values):
                image = np.full((48, 64, 3), value, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                if jitter:
                    frame.pts = i * 200 + int(i == 10)
                    frame.time_base = Fraction(1, 4000)
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
        return path

    def test_repeated_image_can_be_a_shift_or_a_real_pause(self):
        # A duplicated frame followed by a one-frame delay looks exactly like
        # a real pause when the command timeline isn't independently observed.
        info, rows = metadata([FRONT], [40, 40])
        normal = [20 + 65 * (i % 4) for i in range(40)]
        for shifted in (False, True):
            first = normal[:30] + [normal[29]] + normal[30:39] if shifted else normal
            self.write(FRONT, first + [first[-1]] + normal[:39])
            order, repeats = check_videos(self.root, info, rows)
            self.assertEqual(order["status"], "skipped")
            self.assertEqual(repeats["status"], "review" if shifted else "clear")
            data = repeats["details"]
            self.assertEqual(data["compared_pairs"], 78)  # never cross a boundary
            self.assertEqual(data["repeated_pairs"], int(shifted))
            self.assertEqual(data["clips"][0]["repeated_pairs"], int(shifted))
            if shifted:
                self.assertEqual(data["clips"][0]["first_repeat_in_episode"], 30)
                self.assertIn("do not prove", repeats["message"])

    def test_two_views_in_shared_shards(self):
        info, rows = metadata([FRONT, WRIST], [20, 20])
        fast, slow = list(range(20, 220, 10)), list(range(20, 100, 4))
        self.write(WRIST, fast + slow)
        self.write(FRONT, slow + fast)
        order, repeats = check_videos(self.root, info, rows)
        json.dumps([order, repeats], allow_nan=False)
        self.assertEqual(order["status"], "review")
        self.assertEqual(
            [s["verdict"] for s in order["details"]["scores"]], ["clear", "review"]
        )
        self.assertEqual(repeats["details"]["compared_pairs"], 76)
        self.assertEqual(
            check_videos(self.root, info, rows, sample=1)[0]["status"], "clear"
        )
        self.assertEqual(
            check_videos(self.root, info, rows[1:], views=("front", WRIST))[0][
                "status"
            ],
            "clear",
        )

    def test_ambiguous_names_and_tied_motion(self):
        other = "observation.images.overhead"
        info, rows = metadata([WRIST, FRONT, other], [20])
        for key in info["features"]:
            self.write(key, range(20, 220, 10))
        order, repeats = check_videos(self.root, info, rows)
        self.assertEqual(order["status"], "skipped")
        self.assertEqual(repeats["status"], "clear")
        order = check_videos(self.root, info, rows, views=(WRIST, "front"))[0]
        self.assertEqual(order["status"], "uncertain")
        self.assertEqual(
            check_videos(self.root, info, rows, views=("wrist", WRIST))[0]["status"],
            "error",
        )

    def test_short_recording_does_not_borrow_neighbor(self):
        info, rows = metadata([FRONT], [39, 40])
        rows[0]["length"] = 40
        self.write(FRONT, [20 + 65 * (i % 4) for i in range(79)])
        _, repeats = check_videos(self.root, info, rows)
        self.assertEqual(repeats["status"], "uncertain")
        self.assertEqual(repeats["details"]["compared_pairs"], 39)
        self.assertEqual(repeats["details"]["clips"][0]["start_frame"], 39)
        self.assertEqual(repeats["details"]["skipped_clips"][0]["episode"], 0)

    def standalone(self, frames=20, shift=0):
        import duckdb

        info, rows = metadata([FRONT], [20])
        info["total_episodes"] = 1
        rows[0].update(
            {
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": 0,
                "dataset_to_index": 20,
                f"videos/{FRONT}/to_timestamp": 19 / 20,
            }
        )
        self.write(FRONT, [20 + 65 * (i % 4) for i in range(frames)])
        shard = self.root / "data/chunk-000/file-000.parquet"
        shard.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect() as db:
            db.sql(
                'SELECT i AS "index", 0 AS episode_index, i AS frame_index, '
                'i / 20 + IF(i=10, ?, 0) AS "timestamp" FROM range(20) t(i)',
                params=[shift],
            ).write_parquet(str(shard))
        return info, rows

    def test_last_frame_endpoint_needs_complete_standalone_evidence(self):
        info, rows = self.standalone()
        before = json.dumps(rows)
        result = check_videos(self.root, info, rows)[1]
        self.assertEqual(json.dumps(rows), before)
        self.assertEqual(result["status"], "clear")
        self.assertIn("standalone", result["message"])
        self.assertEqual(result["details"]["compared_pairs"], 19)
        clip = result["details"]["clips"][0]
        self.assertTrue(clip["inclusive_end"])
        self.assertEqual(clip["stop_exclusive"], 20)
        # Missing metadata, or a second user outside the sample, must block it.
        info["total_episodes"] = 2
        for es in [rows, rows + [dict(rows[0], episode_index=1)]]:
            report = check_videos(self.root, info, es, sample=1)[1]
            self.assertEqual(report["status"], "uncertain")
            self.assertEqual(report["details"]["checked_clips"], 0)

    def test_last_frame_endpoint_does_not_hide_loss_or_bad_clock(self):
        for frames, shift in [(19, 0), (21, 0), (20, 0.001)]:
            with self.subTest(frames=frames, shift=shift):
                info, rows = self.standalone(frames, shift)
                result = check_videos(self.root, info, rows)[1]
                self.assertEqual(result["status"], "uncertain")
                self.assertEqual(result["details"]["checked_clips"], 0)

    def test_standalone_video_checks_each_picture_time(self):
        # 250 microseconds of jitter at one picture, same count and average rate.
        info, rows = self.standalone()
        self.write(FRONT, range(20), jitter=True)
        result = check_videos(self.root, info, rows)[1]
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["details"]["checked_clips"], 0)

    def test_missing_truncated_and_escaping_files(self):
        info, rows = metadata([WRIST, FRONT], [20])
        self.write(WRIST, range(20, 220, 10))
        for scenario in ("missing", "short", "outside"):
            if scenario == "short":
                self.write(FRONT, range(20, 120, 10))
            if scenario == "outside":
                path = self.write(FRONT, range(20, 100, 4))
                path.symlink_to(path.rename(self.root.parent / "elsewhere.mp4"))
            order, repeats = check_videos(self.root, info, rows)
            self.assertEqual(
                [order["status"], repeats["status"]], ["uncertain", "uncertain"]
            )
            self.assertEqual(repeats["details"]["checked_clips"], 1)
