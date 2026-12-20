"""Offline tests, no ML or video dependencies."""

import json
import unittest
from pathlib import Path

from boundary import analyze
from recount import summarize


def row(i=0, a=0, n=40, span=39, file=0, chunk=0, inclusive=False):
    return dict(
        episode_index=i,
        length=n,
        dataset_from_index=40 * i,
        dataset_to_index=40 * i + n - int(inclusive),
        **{
            "videos/c/chunk_index": chunk,
            "videos/c/file_index": file,
            "videos/c/from_timestamp": a / 30,
            "videos/c/to_timestamp": (a + span) / 30,
        },
    )


def run(*rows):
    return analyze(rows, ["c"], 30)["episodes_by_reason"]


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


class Examples(unittest.TestCase):
    def test_next(self):
        self.assertEqual(run(row(1, 39, span=40), row())["neighbor_at_risk"], 1)

    def test_tail(self):
        self.assertEqual(run(row())["short_span"], 1)

    def test_different_addresses(self):
        for r in [row(1, 39, file=1), row(1, 39, chunk=1), row(1, 40)]:
            self.assertFalse(run(row(), r)["neighbor_at_risk"])

    def test_no_gap(self):
        self.assertFalse(sum(run(row(span=40), row(1, 40, span=40)).values()))

    def test_convention(self):
        self.assertEqual(run(row(inclusive=True))["check_end_convention"], 1)
        self.assertEqual(run(row(inclusive=True, span=38))["short_span"], 1)

    def test_invalid(self):
        for samples in [
            [],
            [row(), row()],
            [row(file=-1)],
            [row(span=float("nan"))],
            [row(span=-1)],
        ]:
            with self.assertRaises(ValueError):
                run(*samples)

    def test_rounding(self):
        self.assertEqual(run(row(span=39.499))["short_span"], 1)
        self.assertFalse(sum(run(row(span=39.501)).values()))

    def test_evidence(self):
        observed = read("audit")
        losses = {
            "clean5": None,
            "clean30": None,
            "early": 6,
            "buffer30": 31,
            "tail": 39,
            "last_file": 106,
        }
        self.assertEqual(set(observed), set(losses))
        actions = list(range(40)) + list(range(100, 140))
        for k, r in observed.items():
            self.assertEqual(r["action_ids"], actions)
            frames = [i for i in actions if i != losses[k]]
            self.assertEqual(r["video_ids"], frames)
            self.assertEqual(r["review"]["reviews"], int(losses[k] is not None))
            for backend, err in [
                ("pyav", "FrameTimestampError"),
                ("torchcodec", "IndexError"),
            ]:
                self.assertEqual(r[backend][0], frames[:40])
                self.assertEqual(
                    r[backend][1], (frames[frames.index(100) :] + [err])[:40]
                )

    def test_costs(self):
        counts = summarize(read("audit"))
        self.assertEqual(counts, read("scores"))
        self.assertEqual(counts["early"]["original"]["wrong"], 34)
        self.assertEqual(counts["early"]["tail_only"]["wrong"], 33)
        self.assertEqual(counts["buffer30"]["original"]["wrong"], 9)
        self.assertEqual(counts["tail"]["hold_episode"]["withheld"], 40)
        self.assertEqual(sum(x["hold_episode"]["wrong"] for x in counts.values()), 0)
