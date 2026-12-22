import unittest, json
from pathlib import Path
import torch
from train import rules, fit
from probe import target_mask

HERE = Path(__file__).resolve().parent


class ModelTests(unittest.TestCase):
    def test_unsupported(self):
        good = torch.zeros(2, 3, dtype=torch.bool)
        for bad in [good.float(), ~good, good[:, :1], good[:, 0]]:
            with self.assertRaises(ValueError):
                target_mask(good, bad)

    def test_mask(self):
        p = torch.tensor([[False, False, True]])
        h = torch.tensor([[False, True, False]])
        self.assertEqual(target_mask(p, h).tolist(), [[False, True, True]])

    def test_synthetic_training(self):
        torch.manual_seed(22)
        d = dict(
            weight=torch.zeros(6, 4),
            bias=torch.zeros(6),
            x=torch.randn(8, 6, 4),
            y=torch.randn(8, 6, 6),
            human=torch.zeros(8, 6, dtype=torch.bool),
            valid=torch.ones(8, 6, dtype=torch.bool),
            pos=torch.arange(8),
            file=torch.zeros(8, dtype=torch.long),
        )
        d["human"][0, 2:] = True
        d["human"][1, :] = True
        d["valid"][2, -1] = False
        train = torch.arange(8) < 6
        r = rules(d, train)
        self.assertEqual(int(r["mask"][0].sum()), 5)
        self.assertEqual(int(r["discard"][0].sum()), 4)
        x = fit(d, r["mask"], 8, epochs=2)
        a = fit(d, r["start"], 8, epochs=2)
        d["y"][d["human"] | ~d["valid"]] = 1000
        d["y"][~train] = -1000
        y = fit(d, r["mask"], 8, epochs=2)
        b = fit(d, r["start"], 8, epochs=2)
        self.assertTrue(torch.equal(x.weight, y.weight))
        self.assertFalse(torch.equal(a.weight, b.weight))

    def test_real_probes(self):
        s = json.loads((HERE / "results/probe.json").read_text())
        self.assertFalse(s["flag_survives_processor"])
        for k in ["fixed_checkpoint_stats", "fixed_dataset_stats"]:
            v = s[k]
            self.assertGreater(v["ordinary"]["mean_heldout_change_after_one_update"], 0)
            self.assertGreater(v["error_only"]["original"]["changed_target_gradient_norm"], 0)
            self.assertEqual(v["both"]["relative_grad_change"], 0)
            self.assertEqual(v["both"]["mean_heldout_change_after_one_update"], 0)
        self.assertEqual(s["padding_control"]["relative_grad_change"], 0)

    def test_no_heldout_in_fit(self):
        d = json.loads((HERE / "results/head.json").read_text())
        self.assertEqual(d["heldout_episodes"], 29)
        self.assertEqual(d["train_episodes"], 20)
        self.assertEqual(len(d["runs"]), 5)
        self.assertEqual(set(map(int, d["paired_by_file"])), {0, 6, 7, 9, 10})
        m = d["methods"]
        self.assertEqual(m["mask"]["valid"], m["placebo"]["valid"])
        self.assertEqual(m["mask"]["examples"], m["start"]["examples"])
        self.assertEqual(m["mask"]["human"], 0)
        self.assertGreater(m["start"]["human"], 0)
