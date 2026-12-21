"""Real public recordings: readback-verified export, not a synchronization repair."""
import argparse
import bisect
import json
import shutil
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes


def reader(root, episode=None, backend="torchcodec"):
    return LeRobotDataset("local/"+root.name,root=root,episodes=None if episode is None else [episode],
                          video_backend=backend,tolerance_s=1e-4)


def table(root):
    return pa.concat_tables([pq.read_table(x) for x in sorted((root/"meta/episodes").rglob("*.parquet"))])


def commands(root):
    return pa.concat_tables([pq.read_table(x,columns=["episode_index","index","timestamp"]) for x in sorted((root/"data").rglob("*.parquet"))]).to_pylist()


def pts_of(path):
    with av.open(str(path)) as c:
        return [float(f.pts*f.time_base) for f in c.decode(video=0)]


def proof(root,row,cmds,pts,fps,cams):
    results={}
    requested=[r for r in cmds if r["episode_index"]==row["episode_index"]]
    requested.sort(key=lambda r:r["index"])
    for cam in cams:
        f="videos/"+cam+"/"
        name=(cam,row[f+"chunk_index"],row[f+"file_index"])
        pp=pts[name]
        start=row[f+"from_timestamp"]
        first=round(start*fps)
        stop=first+row["length"]
        valid=len(requested)==row["length"] and 0<=first<stop<=len(pp) and all(y>x for x,y in zip(pp,pp[1:]))
        for i,r in enumerate(requested,first):
            if not valid: break
            target=start+r["timestamp"]
            lo,hi=bisect.bisect_left(pp,target-1e-4),bisect.bisect_right(pp,target+1e-4)
            if (lo,hi)!=(i,i+1):
                valid=False
                break
        results[cam]={"verified":valid,"range":[first,stop],"surplus":round(row[f+"to_timestamp"]*fps)-stop}
    return results


def change_end(copy,ep,pr,fps):
    for file in (copy/"meta/episodes").rglob("*.parquet"):
        t=pq.read_table(file); epids=t["episode_index"].to_pylist()
        if ep not in epids: continue
        offset=epids.index(ep)
        for camera,item in pr.items():
            field="videos/"+camera+"/to_timestamp"
            values=t[field].to_pylist();values[offset]=item["range"][1]/fps
            i=t.schema.get_field_index(field)
            t=t.set_column(i,field,pa.array(values,type=t.schema.field(i).type))
        pq.write_table(t,file)
        return


def compare(source, dest, ep, cams):
    a=reader(source,ep);b=reader(dest,0)
    assert len(a)==len(b)
    matches={k:0 for k in ["action",*cams]};mae={k:0.0 for k in cams};max_mae={k:0.0 for k in cams}
    for i in range(len(a)):
        x,y=a[i],b[i]
        for k in matches:
            if torch.equal(x[k],y[k]): matches[k]+=1
        for k in cams:
            err=float((x[k]-y[k]).abs().mean())
            mae[k]+=err;max_mae[k]=max(max_mae[k],err)
    return {"rows":len(a),"exact":matches,"mean_abs_pixel_diff_0_1":{k:v/len(a) for k,v in mae.items()},"max_frame_mae":max_mae}


def run(root,outs,ids):
    outs.mkdir(parents=True,exist_ok=True)
    ds=reader(root); fps=ds.fps; cams=ds.meta.video_keys
    rows=table(root).to_pylist(); by_ep={r["episode_index"]:r for r in rows}
    cmds=commands(root); paths={}
    for ep in ids:
        row=by_ep[ep]
        for cam in cams:
            key=(cam,row["videos/"+cam+"/chunk_index"],row["videos/"+cam+"/file_index"])
            paths[key]=root/ds.meta.get_video_file_path(ep,cam)
    timestamps={k:pts_of(p) for k,p in paths.items()}
    result={"fps":fps,"total_episodes":len(rows),"tests":{}}
    for ep in ids:
        out=result["tests"][str(ep)]={"proof":proof(root,by_ep[ep],cmds,timestamps,fps,cams)}
        remove=[n for n in by_ep if n!=ep]
        try:
            stock=outs/f"stock_{ep}"
            delete_episodes(ds,remove,stock,repo_id="local/"+stock.name)
        except Exception as e:
            out["stock"]={"error":type(e).__name__,"message":str(e)[:200]}
        else:
            out["stock"]={"rows":len(reader(stock,0))}
        if not all(x["verified"] for x in out["proof"].values()):
            out["prototype"]="blocked: no unique ordinal correspondence";continue
        work=outs/f"work_{ep}"
        shutil.copytree(root,work,copy_function=shutil.copy2)
        change_end(work,ep,out["proof"],fps)
        dest=outs/f"export_{ep}"
        try:
            delete_episodes(reader(work),remove,dest,repo_id="local/"+dest.name)
            out["prototype"]=compare(root,dest,ep,cams)
        except Exception as e:
            out["prototype"]={"error":type(e).__name__,"message":str(e)[:200]}
        print(ep,out,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("outputs",type=Path);p.add_argument("result",type=Path);p.add_argument("ids",nargs="+",type=int)
    a=p.parse_args();a.result.write_text(json.dumps(run(a.root,a.outputs,a.ids),indent=2)+"\n")
