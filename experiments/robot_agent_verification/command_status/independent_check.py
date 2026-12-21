"""Independent compact recount, separate from audit implementation."""
import sys
import json
from collections import Counter
from pathlib import Path
import hashlib

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == "7af29d9e82fda46cf125bdae3a689a88de30ed5fb909823905786a78f48389cb"
episodes = json.loads(raw)
table = Counter()
commands = Counter()
for row in episodes:
    a = [s["action_success"] for t in row["trajectory"] for s in t["executable_plan"]]
    commands.update(a)
    outcome = row["success"]
    if not a:
        table["empty", outcome] += 1
    elif 0 in a:
        table["has_failed_command", outcome] += 1
    else:
        table["all_positive", outcome] += 1
assert table == {("empty",0):1,("has_failed_command",0):184,
                 ("has_failed_command",1):4,("all_positive",0):1217,
                 ("all_positive",1):361}
assert commands == {0:989,1:22534}
print("Independent recount passed:", len(episodes), "episodes,", sum(commands.values()), "commands.")
print("All positives:", table["all_positive",1], "goal successes;", table["all_positive",0], "goal failures.")
print("Task successes despite command error:", table["has_failed_command",1])
