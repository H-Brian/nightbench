"""Recount the published evidence for huggingface/LIBERO #6. No policy execution."""
from pathlib import Path
import argparse, csv, hashlib, json, math, statistics, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--fetch", action="store_true", help="Verify three original files and regenerate the coding")
parser.add_argument("--cache", type=Path, default=Path("inputs"))
args = parser.parse_args()
target = Path("paired.json")
revision = "8ad42091bde400f6f0960a12bf193423609cc535"
base = "https://raw.githubusercontent.com/Maximellerbach/LIBERO/" + revision + "/"
digests = {"paired-results.csv":"abb7c037c46b06a30235f0db3b95a85b4a08fee59810f25d09aa759e9ed08ea1",
           "run-metadata.json":"e1523fc3d014a7499564d44b12fc031de9d4c470721e78a03e905349f1f0048c",
           "evaluate.py":"59be9fa4a4061ff26968af50554e6444c59778b5f1b3727994f0f9e8242ef5aa"}
versions = ["3.3.7","3.8.1"]
if args.fetch:
    args.cache.mkdir(exist_ok=True)
    for name,digest in digests.items():
        p = args.cache / name
        if not p.exists():
            b = urllib.request.urlopen(base+name,timeout=30).read(100000)
            assert hashlib.sha256(b).hexdigest() == digest
            p.write_bytes(b)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    with (args.cache / "paired-results.csv").open() as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((args.cache / "run-metadata.json").read_text())
    a,b = [meta["runs"][v] for v in versions]
    for key in ["models","lerobot_commit","hf_libero_base","task","initial_state_sha256","policy_weights_sha256",
                "script_sha256","max_steps","resolution","action_steps","settle_steps","noise_seed_formula"]:
        assert a[key] == b[key]
    assert a["script_sha256"] == digests["evaluate.py"]
    assert [int(i["initial_state_id"]) for i in rows] == list(range(50))
    obj = {"revision":revision,"model":a["models"]["policy"],"results":{}}
    for v in versions:
        x = [r["success_"+v] for r in rows]
        assert set(x) == {"True","False"}
        hit = [i for i,t in enumerate(x) if t == "True"]
        xy = [float(r["start_xy_cm_"+v]) for r in rows]
        obj["results"][v] = dict(hits=hit, ended_by_250=[i for i in hit if int(rows[i]["steps_"+v])<=250],
            supported=sum(r["start_on_ramekin_"+v]=="True" for r in rows),
            start_xy_mm=sorted(set(round(10*d,3) for d in xy)))
    if not target.exists():
        target.write_text(json.dumps(obj,indent=2)+"\n")
    assert obj == json.loads(target.read_text())
obs = json.loads(target.read_text())["results"]
left,right = [set(obs[v]["hits"]) for v in versions]
assert left|right <= set(range(50))
assert all(v["hits"] == v["ended_by_250"] for v in obs.values())
loss = len(left-right)
gain = len(right-left)
n = loss+gain
p = min(1,2*sum(math.comb(n,k) for k in range(1+min(loss,gain)))/2**n)
assert (len(left),len(right),loss,gain) == (47,35,14,2)
print("Original data, 50 paired starts. Successes",len(left),len(right),"losses",loss,"gains",gain)
print("Effect, percentage points", 2*(gain-loss), "two-sided exact McNemar",p)
print("Bowl support count and rounded starting offsets in mm", [(v["supported"],v["start_xy_mm"]) for v in obs.values()])
