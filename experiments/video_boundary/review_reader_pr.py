"""Exercise the current LeRobot reader and the proposed #4989 method on real writes."""
import argparse, ast, hashlib, json, math, tempfile
from urllib.request import urlopen
from pathlib import Path
from importlib.metadata import version
import torch
import lerobot
import reproduce as r
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--reader-pr", type=Path, help="Optional cached, pinned PR source")
args = parser.parse_args()
# Run with the pinned main checkout first on PYTHONPATH and the tested CPU dependencies.
source_root = Path(lerobot.__file__).parent
pins = json.loads((root / "sources.json").read_text())["files"]
pins["datasets/dataset_reader.py"] = "67136aa30336f970cee85db5e47f0ca1493b9507786abf17ba56cf4c38b25631"
for path, digest in pins.items():
    assert hashlib.sha256((source_root / path).read_bytes()).hexdigest() == digest, path
url = "https://raw.githubusercontent.com/huggingface/lerobot/e1535ae29df11a53c48fc44569948bf9e23a791e/src/lerobot/datasets/dataset_reader.py"
if args.reader_pr:
    candidate = args.reader_pr.read_bytes()
else:
    with urlopen(url, timeout=60) as response:
        candidate = response.read()
assert hashlib.sha256(candidate).hexdigest() == "b50e421da92b0565530ad3947dbf5da2bbb3cc454fc4ddeddaab2db157657229"
pr = ast.parse(candidate)
method=next(n for a in pr.body if isinstance(a,ast.ClassDef) and a.name=='DatasetReader' for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='_validate_episode_metadata')
ns={'math':math}
exec(compile(ast.Module(body=[method],type_ignores=[]),'<pinned #4989 method>','exec'),ns)
guard=ns[method.name]
torch.set_num_threads(1)
result={}
for name in ('clean30','buffer30','early','tail','last_file'):
 cap,stall=r.CASES[name]
 with tempfile.TemporaryDirectory() as tmp:
  folder=Path(tmp)/'local'
  r.capture(folder,cap,stall)
  row=r.inspect(folder,cap,stall)
  row['readers']={backend:[r.load(folder,e,backend) for e in (0,1)] for backend in ('pyav','torchcodec')}
  row['guard']=[]
  for ep in (0,1):
   ds=r.LeRobotDataset(r.ID,root=folder,episodes=[ep],video_backend='pyav')
   try:
    guard(ds.reader)
    row['guard'].append('accept')
   except ValueError as e:row['guard'].append('reject: '+str(e))
  # Both readers must agree on picture IDs for successful reads. A final
  # end-of-file error may have a different exception type.
  for a, b in zip(row["readers"]["pyav"], row["readers"]["torchcodec"]):
   assert all(x==y or (isinstance(x,str) and isinstance(y,str)) for x,y in zip(a,b))
  assert row["guard"] == ["accept","accept"]
  expected = {"clean30":39,"buffer30":100,"early":100,"tail":100,"last_file":39}
  assert row["readers"]["pyav"][0][-1] == expected[name]
  print(name,row['guard'],row['readers']['pyav'][0][-1],flush=True)
  result[name]=row
args.output.write_text(json.dumps(result,indent=2)+'\n')
