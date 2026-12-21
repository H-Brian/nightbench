"""Fresh CPU integration sweep: shared-file boundary controls, two decoders."""
import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from probe import CAMS, FPS, edit_interval, marker, record
from editor_probe import write_video


def copy_fixture(source, path):
    if not path.exists():
        shutil.copytree(source, path)
    return path


def update_timestamp(path, global_idx, value):
    for p in (path / "data").rglob("*.parquet"):
        table = pq.read_table(p)
        indexes = table["index"].to_pylist()
        if global_idx not in indexes:
            continue
        values = table["timestamp"].to_pylist()
        values[indexes.index(global_idx)] = value
        i = table.schema.get_field_index("timestamp")
        pq.write_table(table.set_column(i, "timestamp", pa.array(values, type=table.schema.field(i).type)), p)
        return
    raise AssertionError("missing fixture row")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, drops, separate in [("clean",0,False),("drop",1,False),("separate",0,True)]:
        if not (root/name).exists():
            record(root/name,drops=drops,separate=separate)

    path = root/"different_chunks"
    if not path.exists():
        copy_fixture(root/"separate",path)
        for cam in CAMS:
            before=path/"videos"/cam/"chunk-000"/"file-001.mp4"
            after=path/"videos"/cam/"chunk-001"/"file-000.mp4"
            after.parent.mkdir()
            before.rename(after)
            edit_interval(path,cam,1,{"chunk_index":1,"file_index":0})

    path=root/"mixed_cameras"
    if not path.exists():
        copy_fixture(root/"drop",path)
        shutil.rmtree(path/"videos"/CAMS[1])
        shutil.copytree(root/"separate"/"videos"/CAMS[1],path/"videos"/CAMS[1])
        edit_interval(path,CAMS[1],1,{"file_index":1,"from_timestamp":0,"to_timestamp":40/FPS})

    path=root/"duplicate_start"
    if not path.exists():
        copy_fixture(root/"clean",path)
        edit_interval(path,CAMS[0],1,{"from_timestamp":0,"to_timestamp":40/FPS})

    for name,dropped in [("reverse_clean",False),("reverse_drop",True)]:
        path=root/name
        if not path.exists():
            copy_fixture(root/"clean",path)
            for j,cam in enumerate(CAMS):
                codes=list(range(100,140))
                if dropped and j==0:
                    codes.remove(131)
                start=len(codes)
                codes+=list(range(40))
                video=next((path/"videos"/cam).rglob("*.mp4"))
                write_video(video,[c+112*j for c in codes])
                edit_interval(path,cam,1,{"from_timestamp":0,"to_timestamp":start/FPS})
                edit_interval(path,cam,0,{"from_timestamp":start/FPS,"to_timestamp":len(codes)/FPS})

    path=root/"almost_cross"
    if not path.exists():
        copy_fixture(root/"drop",path)
        update_timestamp(path,39,39/FPS-0.00005)

    path=root/"actual_cross"
    if not path.exists():
        copy_fixture(root/"clean",path)
        update_timestamp(path,39,40/FPS)

    path=root/"inclusive"
    if not path.exists():
        copy_fixture(root/"separate",path)
        edit_interval(path,CAMS[0],0,{"to_timestamp":39/FPS})

    return root


CASES = [
    ("clean",0,1e-4),("clean",1,1e-4),("clean",0,0.04),
    ("drop",0,1e-4),("drop",1,1e-4),
    ("different_chunks",0,1e-4),("different_chunks",1,1e-4),
    ("mixed_cameras",0,1e-4),("mixed_cameras",1,1e-4),
    ("duplicate_start",0,1e-4),("duplicate_start",1,1e-4),
    ("reverse_clean",0,1e-4),("reverse_clean",1,1e-4),
    ("reverse_drop",0,1e-4),("reverse_drop",1,1e-4),
    ("almost_cross",0,1e-4),("actual_cross",0,1e-4),
    ("inclusive",0,1e-4),
]

REJECT = {
    ("drop",0),("mixed_cameras",0),("duplicate_start",0),("duplicate_start",1),
    ("reverse_drop",1),("almost_cross",0),("actual_cross",0),
}


def measure(root,name,ep,tol,backend,delta):
    try:
        ds=LeRobotDataset(
            "synthetic/"+name, root=root/name, episodes=[ep],
            delta_timestamps={k:[-1/FPS,0,1/FPS] for k in ("action",*CAMS)} if delta else None,
            tolerance_s=tol, video_backend=backend,
        )
    except Exception as e:
        return {"rejected":type(e).__name__,"message":str(e)}
    rows={}
    for idx in [0,12,30,31,38,39]:
        try:
            b=next(iter(DataLoader(ds,batch_size=1,sampler=[idx],num_workers=0)))
            acts=[int(x) for x in b["action"][0].reshape(-1).tolist()]
            pictures={}
            for j,k in enumerate(CAMS):
                v=b[k][0]
                if v.ndim==3:
                    v=v.unsqueeze(0)
                pictures[k]=[marker(f)-112*j for f in v]
            rows[str(idx)]={"actions":acts,"images":pictures,"correct":all(v==acts for v in pictures.values())}
        except Exception as e:
            rows[str(idx)]={"error":type(e).__name__,"message":str(e)[:250]}
    return {"rows":rows,"correct":sum(r.get("correct",False) for r in rows.values())}


def run(root):
    prepare(root)
    results=[]
    for name,ep,tolerance in CASES:
        for backend in ("pyav","torchcodec"):
            for delta in (False,True):
                out=measure(root,name,ep,tolerance,backend,delta)
                results.append({"case":name,"episode":ep,"tolerance":tolerance,"backend":backend,"delta":delta,
                                "expected_reject":(name,ep) in REJECT,**out})
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fixtures",type=Path)
    p.add_argument("result",type=Path)
    a=p.parse_args()
    a.result.write_text(json.dumps(run(a.fixtures),indent=2)+"\n")
