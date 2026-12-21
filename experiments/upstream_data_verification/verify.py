"""Recount saved results, not a fresh trial."""
import json
from pathlib import Path

def read(name): return json.loads(Path(name+".json").read_text())

for name,expect in (("baseline",0),("v1",24),("candidate",28)):
    r=read(name)
    assert len(r)==72 and sum(x["expected_reject"] for x in r)==28
    assert sum(bool(x.get("rejected")) and x["expected_reject"] for x in r)==expect
    assert all(x.get("correct")==6 for x in r if not x["expected_reject"])
r=read("public-box-result")["tests"]
assert sum(x["prototype"]["rows"] for x in r.values())==575 and all(x["stock"]["error"]=="AssertionError" for x in r.values())
for k in ("17","35"):
    assert set(r[k]["prototype"]["exact"].values())=={r[k]["prototype"]["rows"]}
assert set(read("lossless-result")["exact"].values())=={179}
assert set(read("public-eraser-result")["tests"]["0"]["prototype"]["exact"].values())=={432}
for k,n in (("clean",0),("interior_drop",275),("tail_drop",0),("count_neutral",22)):
    results=read("robo-result")[k]
    assert len(results)==20 and sum(x["valid"] for x in results)==300 and sum(x["wrong"] for x in results)==n
    assert all(x["top_wrong"]==0 for x in results)
print("All recorded counts verified.")
