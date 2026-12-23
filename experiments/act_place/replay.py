"""Recheck a single matched trial in a fresh simulator, save its traces."""

import os
import csv
import numpy as np
from evaluate import evaluate, PHASE


def replay():
    traces = []
    for mode in ("mix", "fix_mix", "0"):
        row, trace = evaluate(mode, 101, 7006, 1, replay=True)
        with open(f"{mode}_101.csv") as f:
            saved = next(r for r in csv.reader(f) if r[2] == "7006")
        assert (
            saved[:6] == list(map(str, row[:6]))
            and abs(float(saved[6]) - row[6]) < 0.01
        )
        print(mode, row[3:], trace[-1].round(4), flush=True)
        traces.append(trace)
    return traces


if __name__ == "__main__":
    traces = replay()
    os.chdir("no_clock")
    PHASE.fill(0)
    traces.extend(replay())
    os.chdir("..")
    np.save("trace.npy", np.array(traces))
