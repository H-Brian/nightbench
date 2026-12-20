"""Small local fixtures only. No policy weights, network or motors."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from nightbench.cli import main
from nightbench.stress import assess, describe


class StressTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "meta").mkdir()
        self.stats = self.root / "meta/stats.json"
        self.trace = self.root / "readings.csv"
        self.policy = self.root / "policy_preprocessor.json"
        self.state = {
            "min": [0, 4, 0],
            "max": [0, 4, 6],
            "mean": [0, 4, 3],
            "std": [0, 1.48e-6, 2],
        }
        self.write()

    def write(self, **changes):
        self.stats.write_text(
            json.dumps({"observation.state": {**self.state, **changes}})
        )

    def processor(self, filename="norm.safetensors", **changes):
        config = {
            "features": {"observation.state": {"shape": [3], "type": "STATE"}},
            "norm_map": {"STATE": "MEAN_STD"},
            "eps": 1e-6,
            **changes,
        }
        step = {
            "registry_name": "normalizer_processor",
            "config": config,
            "state_file": filename,
        }
        self.policy.write_text(json.dumps({"steps": [step]}))

    def test_issue_example_and_control(self):
        report = assess(self.root, delta=0.2, limit=1)
        a, b, c = report["channels"]
        self.assertEqual(a["magnitude"], 20_000_000)
        self.assertAlmostEqual(b["magnitude"], 134228.1879, places=3)
        self.assertTrue(b["equal_bounds"])
        self.assertAlmostEqual(c["magnitude"], 0.1)
        self.assertEqual(report["above_limit"], [0, 1])
        self.assertTrue(report["assumed_mode"])
        self.assertIn("Hypothetical", describe(report))
        self.assertEqual(assess(self.root, delta=0, limit=0)["above_limit"], [])

    def test_trace_with_constant_bias_and_moving_reading(self):
        self.trace.write_text("2,1\n1,4.2\n6,4.2\n")
        out = assess(self.root, trace=self.trace, limit=2)
        self.assertEqual(out["samples"], 2)
        self.assertEqual(out["above_limit"], [1])
        b, c = out["channels"]
        self.assertAlmostEqual(b["magnitude"], 134228.1879, places=3)
        self.assertEqual(b["normalized_span"], 0)
        self.assertAlmostEqual(c["magnitude"], 1.5)
        self.assertAlmostEqual(c["normalized_span"], 2.5)
        self.assertIn("training mean", describe(out))

    def test_header_and_data_are_strict(self):
        for trace in [
            "",
            "3\n0\n",
            "0,0\n1,2\n",
            "2\n",
            "02\n3\n",
            "1\nNaN\n",
            "0,1\n0\n",
            "0\ninf\n",
            "1\n,\n",
            '0\n"oops',
        ]:
            self.trace.write_text(trace)
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                assess(self.root, trace=self.trace)

    def test_input_validation(self):
        for bad in [
            {"std": [1, -1, 2]},
            {"std": [[1], 2, 3]},
            {"max": [1, 2, 3]},
            {"std": [1, None, 2]},
            {"std": []},
            {"mean": [0, 1]},
            {"std": [0, 0, float("inf")]},
        ]:
            self.write(**bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                assess(self.root, delta=0.1)
        self.write()
        for args in [
            {},
            {"delta": -1},
            {"delta": 1, "limit": float("nan")},
            {"delta": 0, "trace": self.trace},
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                assess(self.root, **args)

    def test_unsupported_processors(self):
        for opts in [
            {"norm_map": {"STATE": "MIN_MAX"}},
            {"normalize_observation_keys": []},
            {"eps": 0},
            {"filename": "../model.safetensors"},
            {"filename": "model.pt"},
        ]:
            self.processor(**opts)
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                assess(self.policy, delta=0.1)
        with self.assertRaisesRegex(ValueError, "Both inputs"):
            assess(self.root, delta=0.1)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "Optional processor support"
    )
    def test_saved_config_and_mean(self):
        import numpy as np
        from safetensors.numpy import save_file

        self.processor()
        arrays = {
            f"observation.state.{k}": np.array(v, dtype="float32")
            for k, v in self.state.items()
        }
        target = self.root / "norm.safetensors"
        save_file(arrays, str(target))
        out = assess(self.policy, delta=0.2)
        self.assertFalse(out["assumed_mode"])
        self.assertEqual(out["epsilon"], 1e-6)
        self.assertAlmostEqual(out["channels"][0]["magnitude"], 200_000)
        del arrays["observation.state.mean"]
        save_file(arrays, str(target))
        with self.assertRaisesRegex(ValueError, "mean"):
            assess(self.policy, delta=0.2)

    def test_names_cli_and_exit_codes(self):
        names = ["left", "right", "head"]
        self.stats.with_name("info.json").write_text(
            json.dumps({"features": {"observation.state": {"names": names}}})
        )
        args = ["stress", str(self.root), "--delta", "0.2", "--format", "json"]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(args), 0)
        self.assertEqual(
            [r["name"] for r in json.loads(out.getvalue())["channels"]], names
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(main(args + ["--limit", "10"]), 1)
            self.assertEqual(main(args + ["--limit", "-1"]), 2)
        self.assertIn("nonnegative", err.getvalue())


class ExhibitTests(unittest.TestCase):
    """Detect drift between the offline chart and the paired, saved evaluations."""

    def test_saved_comparisons(self):
        import statistics

        root = Path(__file__).resolve().parents[1] / "experiments/input_stress"
        studies = json.loads((root / "results.json").read_bytes())["models"]
        html = (root / "Nightbench-Input-Lab.html").read_text(encoding="utf-8")
        chart, _ = json.JSONDecoder().raw_decode(html.split("const trials=", 1)[1])
        self.assertEqual(chart.keys(), studies.keys())
        for key, study in studies.items():
            self.assertEqual(len(study["runs"]), 78)
            rows = []
            for col in (None, 12, 13, 0 if key == "left" else 6):
                for offset in [0] if col is None else [0.0001, 0.001, 0.01, 0.2]:
                    group = [
                        r
                        for r in study["runs"]
                        if r["index"] == col and r["delta"] == offset
                    ]
                    self.assertEqual(len(group), 6)
                    self.assertEqual(len({r["shift"] for r in group}), 1)
                    ridge = next(r for r in group if r["model"] == "ridge")
                    if col in (12, 13):
                        self.assertEqual(ridge["change"], 0)
                    nn = [r["error"] for r in group if r["model"].startswith("relu_")]
                    self.assertEqual(len(nn), 5)
                    rows.append(
                        [
                            offset,
                            ridge["shift"],
                            ridge["error"],
                            statistics.median(nn),
                            min(nn),
                            max(nn),
                        ]
                    )
            self.assertEqual(rows, chart[key])
