"""Plain-English preview for trusted local recordings. Does not alter the input."""

import sys
from pathlib import Path

from intervals import scan


def spans(pairs):
    return ", ".join(str(i) if i == j else f"{i}–{j}" for i, j in pairs[:12]) + (
        " …" if len(pairs) > 12 else ""
    )


def review(path):
    print("Command numbers start at zero. Times alone cannot certify image identity.")
    for x in scan(path):
        print(f"\n{x['camera']}   chunk {x['chunk']}   file {x['file']}")
        print(
            f"{x['requested']} commands, {x['packets']} video packets, {x['mean_fps']:.5f} average frames per second."
        )
        for k, label in [
            ("no_time", "No matching picture time"),
            ("ambiguous", "Timing ambiguous"),
            ("outside", "Outside recorded interval"),
        ]:
            if x[k]:
                print(label + " at commands " + spans(x[k]) + ".")
        if x["no_time"]:
            print(
                "Read the surrounding commands and the last row too. A decoder can lose more than the missing picture."
            )
        if x["other_position"]:
            print(
                "Check picture identity against the source at commands "
                + spans(x["ordinal_disagreements"])
                + "."
            )
        if not x["dense"]:
            print("Command order cannot establish picture position for this file.")
        for e in x["edit_conflicts"]:
            print(
                f"Episode {e['episode']} has {e['commands']} commands over {e['expected_ticks']} nominal frame periods. A trim may fail even if the commands load."
            )
        if not any(x[k] for k in ["no_time", "ambiguous", "outside", "other_position"]):
            print(
                "Every query has a unique time match. Decoding and source comparison are still needed."
            )


if __name__ == "__main__":
    review(Path(sys.argv[1]))
