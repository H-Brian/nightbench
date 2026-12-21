"""Offline consistency checks. No images are read and no video processing is repeated."""

import json
import sys
from pathlib import Path

from score import summarize


def verify(d):
    def get(k):
        return json.loads((d / (k + ".json")).read_text())

    clocks = get("screens")
    labels = ("release", "base5461", "base5579", "main", "fix5461", "fix5579")
    a = [[24, 374], [376, 423]]
    real = [[241, 2249], [2251, 2667]]
    both = ("observation.images.top", "observation.images.wrist")
    for label in labels:
        snapshot = get(label)
        fixed = label.startswith("fix")
        if label != "release":
            for k, h in snapshot["files"].items():
                assert pins[label]["file_sha256"]["src/lerobot/datasets/" + k] == h
        assert snapshot["edits"]["special"]["duration_assert"]
        for k, v in snapshot["merges"].items():
            failed = not fixed and k in (
                "synthetic_reverse",
                "recorded_reverse",
                "new_reverse",
            )
            if failed:
                assert (
                    v.get("error") == "ValueError"
                    and v["errno"] == 22
                    and label + "/" + k not in clocks
                )
                continue
            assert v["built"]
            bad = k in ("synthetic", "new", "recorded") and not fixed
            for t in clocks[label + "/" + k]:
                assert (
                    t["packets"] == t["requested"] and t["dense"] and not t["ambiguous"]
                )
                assert t["no_time"] == ((real if k == "recorded" else a) if bad else [])
                assert t["other_position"] == (
                    ({"2250": 256} if k == "recorded" else {"375": 64}) if bad else {}
                )
            if k.startswith(("synthetic", "clean", "new")):
                for reader in ["pyav", "torchcodec"]:
                    r = get(label + "-" + reader)[k]
                    assert r["summary"] == (
                        {"correct": 24, "wrong": 1, "FrameTimestampError": 399}
                        if bad
                        else {"correct": 424}
                    )
                    assert len(set(r["commands"])) == 424
                    for i, cam in enumerate(both):
                        view = r["views"][cam]
                        assert view["linear_markers"] == [
                            n + i * 32768 for n in r["commands"]
                        ]
                        assert view["wrong"] == (
                            {"375": 104 + i * 32768} if bad else {}
                        )
                        assert set(map(int, view["errors"])) == (
                            set(range(24, 424)) - {375} if bad else set()
                        )
    for r in clocks["raw"]:
        assert r["requested"] == 10249 and r["packets"] == 10319
        assert not r["no_time"] and not r["ambiguous"] and r["other_position"] is None
        assert [e["episode"] for e in r["edit_conflicts"]] == [17, 35, 41]
        assert r["ordinal_disagreements"] == [[3897, 10248]]
    assert get("release")["edits"]["unrelated"]["duration_assert"]
    assert get("release")["edits"]["exclude"]["built"]
    iso = get("isolated")
    for i, v in iso["edits"].items():
        if int(i) in (17, 35, 41):
            assert v["duration_assert"]
        else:
            assert v["built"]
    assert iso["joins"]["back"]["error"] == "ValueError"
    for b in ["pyav", "torchcodec"]:
        for name in ["back_split", "forward_split"]:
            assert iso["joins"][name][b]["summary"] == {"correct": 424}
        single = iso["joins"]["forward"][b]["views"]
        assert not single[both[0]]["wrong"] and not single[both[0]]["errors"]
        assert (
            single[both[1]]["wrong_ids"] == {"375": 104}
            and len(single[both[1]]["errors"]) == 399
        )
        assert all(x["equal"] == 584 for x in get("public-" + b)["views"].values())
        confirm = get("confirm-" + b)
        assert confirm["collision"] == dict(
            command=2250, both_pictures=256, verified=True
        )
        for k in ["release/recorded_split", "fix5461/recorded", "fix5579/recorded"]:
            assert confirm[k] == dict(
                correct=2668 if b == "torchcodec" else 8, differ=[], errors={}
            )
        ctl = get("controls")
        assert ctl["gap"][b]["summary"] == {"FrameTimestampError": 8, "correct": 16}
        assert ctl["tail"][b]["summary"] == {"correct": 24}
        assert ctl["swap"][b]["summary"]["wrong"] == 8
        assert ctl["repeat"][b]["summary"]["wrong"] == 1
        assert get("reorder")[b]["summary"] == {"correct": 24}
        assert get("hole")[b]["15"] == [15, 8]
    assert get("views")["reverse_split_equal_after_rotation"] == 2668
    assert [v["n_compared"] for v in get("subset")] == [575, 98]
    z = get("public-joined")["release/recorded"]
    assert z["errors"] == {"FrameTimestampError": real}
    for k in both:
        assert z["views"][k] == dict(equal=241, different={"2250": 256}, unlocated=[])
        assert get("views")["release/recorded"][k]["FrameTimestampError"] == real
    windows = get("windows")
    for n, pair in [
        ("gap", (2, 1)),
        ("tail", (1, 2)),
        ("special", (0, 0)),
        ("release/recorded", (0, 2)),
    ]:
        assert (windows[n]["stock"], windows[n]["candidate"]) == pair
    for k, v in get("archived-windows").items():
        if "/fix" in k:
            assert v["stock"] == 0 and v["candidate"] == 6
    assert get("scores") == dict(
        gop4=summarize(get("loss")), gop8=summarize(get("challenge")["cases"])
    )
    assert get("scores")["gop8"]["torchcodec"]["through_key_and_tail"] == dict(
        hits=90, miss=0, extra=24
    )
    for k in ["release/recorded", "release/synthetic", "gap"]:
        v = get("baselines")[k]
        assert v["inspect"]["timing"] == "clear" and bool(v["video_warnings"]) == (
            k != "gap"
        )
    c = get("others")["cases"]
    assert all(
        v["violations"] == 2666
        for v in c["release/recorded"]["embodied-sync"]["videos"]
    )
    assert all(
        v["pts_gap_count"] == 2427
        for v in c["release/recorded"]["DataDoctor"]["videos"]
    )
    assert (
        c["release/recorded_split"]["embodied-sync"]["passed"]
        and c["release/recorded_split"]["DataDoctor"]["severity"] == "PASS"
    )
    print(
        "Verified saved counts, row ranges, branch controls, counterexamples, view checks and tool comparisons."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    home = Path(__file__).resolve().parent
    pins = json.loads((home / "sources.json").read_text())["snapshots"]
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else home / "data")
