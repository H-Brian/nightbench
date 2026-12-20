"""Run the current and proposed exact statistics functions on pinned public rows."""
import argparse, ast, hashlib, json
from urllib.request import urlopen
from pathlib import Path
import numpy as np
import duckdb
from fetch import fetch_groups
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cache", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--offline", action="store_true", help="Use only verified cached inputs and source files")
args = parser.parse_args()
names = ("can", "left", "right")
datasets = json.loads((root / "precision_sources.json").read_text())
fetch_groups(args.cache, {k:datasets[k] for k in names}, args.offline)
def get_source(sha, filename, digest):
 path = args.cache / filename
 if path.exists() or args.offline:
  data = path.read_bytes()
 else:
  with urlopen(f"https://raw.githubusercontent.com/huggingface/lerobot/{sha}/src/lerobot/datasets/compute_stats.py", timeout=60) as response:
   data = response.read()
 assert hashlib.sha256(data).hexdigest() == digest
 if not path.exists():
  path.write_bytes(data)
 return path
def funcs(path):
 tree=ast.parse(path.read_text())
 names={'DEFAULT_QUANTILES','RunningQuantileStats','_reshape_stats_by_axis','_reshape_for_image_stats','_reshape_for_vector_stats','_reshape_for_feature_stats','_reshape_for_global_stats','_reshape_single_stat','_prepare_array_for_stats','_compute_basic_stats','get_feature_stats','aggregate_feature_stats'}
 body=[n for n in tree.body if (isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names) or (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names)]
 ns={'np':np}
 exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns)
 return ns['get_feature_stats'],ns['aggregate_feature_stats']
src = [
 get_source("7b8becc3678ce997f3ed942d2f46db538642b266", "main-compute_stats.py", "0ca3602ac88e8a3ed97111665ffe02547f7a709841ccb5aea131810b7c2f2ede"),
 get_source("8b9f135e512d3acac82a43c55126ca028e2cf57a", "pr4704-compute_stats.py", "d824663f15f533cdcddc462e4f94b99be7875d9bc9fc3ed5b2c8f288f274df57"),
]
results={}
for name in ['can','left','right']:
 folder=args.cache/name
 info=json.loads((folder/'meta/info.json').read_text())
 stored=json.loads((folder/'meta/stats.json').read_text())
 paths=[str(p) for p in folder.glob('data/**/*.parquet')]
 raw=duckdb.read_parquet(paths).project('episode_index, frame_index, "observation.state", action').order('episode_index,frame_index').fetchnumpy()
 lens=np.unique(raw['episode_index'],return_counts=True)[1]
 out={}
 for feature in ['observation.state','action']:
  vals=np.stack(raw[feature])
  fixed=np.ptp(vals,axis=0)==0
  direct=vals.std(0,dtype=np.float64)
  row={'frames':len(vals),'constant':int(fixed.sum()),'stored_positive':int(np.count_nonzero(fixed & (np.array(stored[feature]['std'])>0)))}
  for label,p in zip(['main','pr4704'],src):
   calc,merge=funcs(p)
   agg=merge([calc(x,axis=0,keepdims=False) for x in np.split(vals,np.cumsum(lens)[:-1])])
   row[label]={'reproduces_saved_float32_mean_and_std': all(np.array_equal(np.array(stored[feature][k],dtype='f'),agg[k].astype('f').reshape(-1)) for k in ('mean','std')),
    'nonzero_constant_std':int(np.count_nonzero(agg['std'][fixed])),
    'max_constant_std':float(np.max(agg['std'][fixed],initial=0)),
    'max_abs_std_error':float(np.max(np.abs(agg['std']-direct)))}
  out[feature]=row
 results[name]=out
 print(name,out,flush=True)
assert sum(v["constant"] for d in results.values() for v in d.values()) == 51
assert sum(v["main"]["nonzero_constant_std"] for d in results.values() for v in d.values()) == 1
assert sum(v["pr4704"]["nonzero_constant_std"] for d in results.values() for v in d.values()) == 0
args.output.write_text(json.dumps(results,indent=2)+'\n')
