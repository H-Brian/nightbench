import argparse
from pathlib import Path
from fetch_rl import verify_or_get

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    print(verify_or_get(a.folder, Path(__file__).with_name("hil_sources.json"), a.check))
