"""Repeat from downloaded inputs in the current directory. Results go under run/."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-u", str(HERE / args[0]), *args[1:]], check=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This study requires Python assertions.")
    if not Path("orig/src/train.py").exists():
        raise SystemExit("First run python fetch.py")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ.setdefault("MKL_NUM_THREADS", "6")
    if Path("run").exists():
        raise SystemExit("Move the existing run directory before starting fresh.")
    run("encode.py")
    run("audit.py")
    run("splits.py")
    run("extra.py")
    for k in ["logreg", "avgpool", "latepool"]:
        run("fit.py", k)
        run("supplement.py", k)
        run("compute.py", k)
    run("verify_archive.py")
    run("sensitivity.py")
    run("check.py")
    run("compare.py", "--write")
