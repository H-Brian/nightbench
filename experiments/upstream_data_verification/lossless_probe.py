"""Optional local experiment: lossless H.264 re-encode only in disposable work copy."""
from pathlib import Path
import argparse,json,shutil
from public_export import reader,compare
from lerobot.datasets.dataset_tools import delete_episodes

def run(source,work,outputs,ep):
    outputs.mkdir(parents=True,exist_ok=True)
    copy=outputs/"lossless_work"
    shutil.copytree(work,copy)
    meta=copy/"meta/info.json"
    info=json.loads(meta.read_text())
    for key,feature in info["features"].items():
        if feature["dtype"]!="video":continue
        assert feature["info"]["video.codec"]=="h264"
        feature["info"]["video.crf"]=0
        feature["info"]["video.preset"]="ultrafast"
    meta.write_text(json.dumps(info))
    ds=reader(copy); dest=outputs/"export"
    delete_episodes(ds,[i for i in range(ds.meta.total_episodes) if i!=ep],dest,repo_id="local/lossless")
    return compare(source,dest,ep,ds.meta.video_keys)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("work",type=Path);p.add_argument("out",type=Path);p.add_argument("result",type=Path);p.add_argument("ep",type=int)
    a=p.parse_args();a.result.write_text(json.dumps(run(a.source,a.work,a.out,a.ep),indent=2)+"\n")
