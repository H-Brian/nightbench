"""Exercise the saved comparison in CI without downloading models or recordings."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from experiments.training_targets.verify import verify


class TestTrainingTargets(unittest.TestCase):
    def test_recount(self):
        results = Path(__file__).resolve().parents[1] / "experiments" / "training_targets" / "results"
        with redirect_stdout(StringIO()):
            verify(results)
