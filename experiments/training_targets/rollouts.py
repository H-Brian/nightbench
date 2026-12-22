"""Check targets against the unfiltered Parquet table. Never send robot commands."""

import json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parent
EPISODES = json.loads((HERE / "selection_result.json").read_text())["selected"]
DATASET = "TakuyaHiraoka/so101_pick_diverse_objects_rl_round1"
CAM = "observation.images.wrist"
STATE = "observation.state"
H = 100
TRAIN_FILES = [3, 5]


def load(root, extras=False):
    keys = ["action"] + (["is_intervention"] if extras else [])
    d = LeRobotDataset(
        DATASET,
        root=Path(root).resolve(),
        episodes=EPISODES,
        delta_timestamps={k: [j / 30 for j in range(H)] for k in keys},
        video_backend="pyav",
    )
    assert d.fps == 30 and len(d) == 17437 and d.delta_indices["action"] == list(range(H))
    return d


class Reference:
    def __init__(self, root):
        root = Path(root)
        t = pq.read_table(sorted((root / "data").rglob("*.parquet")))
        self.a = torch.tensor(t["action"].to_pylist(), dtype=torch.float32)
        self.h = torch.tensor(t["is_intervention"].to_pylist(), dtype=torch.float32).flatten().bool()
        self.ep = torch.tensor(t["episode_index"].to_pylist(), dtype=torch.long)
        self.frame = torch.tensor(t["frame_index"].to_pylist(), dtype=torch.long)
        assert self.a.shape == (46016, 6) and len(self.h) == 46016
        self.ends = torch.bincount(self.ep).cumsum(0)
        self.indices = torch.where(torch.isin(self.ep, torch.tensor(EPISODES)))[0]
        assert (
            torch.nonzero(torch.tensor(t["next.reward"].to_pylist()).flatten()).flatten().tolist()
            == (self.ends[EPISODES] - 1).tolist()
        )
        m = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet")))
        assert m["episode_index"].to_pylist() == list(range(101))
        self.file = torch.tensor(m["videos/" + CAM + "/file_index"].to_pylist())
        self.offsets = {ep: int(torch.where(self.ep[self.indices] == ep)[0][0]) for ep in EPISODES}
        self.switches = {
            e: int(self.frame[(self.ep == e) & self.h].min())
            for e in EPISODES
            if ((self.ep == e) & self.h).any()
        }
        assert self.switches == {34: 233, 38: 168, 39: 277, 41: 140, 43: 194}

    def check(self, b):
        i = b["index"].flatten()
        e = self.ep[i]
        assert torch.equal(e, b["episode_index"].flatten())
        assert torch.equal(self.frame[i], b["frame_index"].flatten())
        j = i[:, None] + torch.arange(H)
        pad = j >= self.ends[e, None]
        j = torch.minimum(j, self.ends[e, None] - 1)
        assert torch.equal(pad, b["action_is_pad"])
        assert torch.equal(self.a[j], b["action"])
        assert torch.all(self.ep[j] == e[:, None])
        if "is_intervention_is_pad" in b:
            assert torch.equal(pad, b["is_intervention_is_pad"])
            assert torch.equal(b["is_intervention"].reshape(j.shape).bool(), self.h[j])
        else:
            assert torch.equal(b["is_intervention"].flatten().bool(), self.h[i])
        return self.h[j] & ~pad


def census(root, path):
    ref = Reference(root)
    ds = load(root)
    # Only this exhaustive pass skips MP4 decoding. All model runs load real images.
    ds._query_videos = lambda *args, **kwargs: {}
    seen = []
    counts = Counter()
    for b in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        human = ref.check(b)
        valid = ~b["action_is_pad"]
        assert b["is_intervention"].numel() == len(human)
        first = ~human[:, 0]
        counts.update(
            starts=len(human),
            human_starts=int((~first).sum()),
            human_slots=int(human.sum()),
            valid_slots=int(valid.sum()),
            pad=int((~valid).sum()),
            crossovers=int(human[first].any(1).sum()),
            human_after_robot_start=int(human[first].sum()),
            valid_after_robot_start=int(valid[first].sum()),
        )
        seen.extend(b["index"].tolist())
        if len(seen) % 2048 == 0:
            print(len(seen), flush=True)
    assert seen == ref.indices.tolist()
    assert list(counts.values()) == [17437, 1098, 109800, 1501150, 242550, 495, 24750, 1416100]
    print(counts, flush=True)
    Path(path).write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    census(*sys.argv[1:])
