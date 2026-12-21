"""Actual pinned Robo-JEPA local loader, synthetic numbered actions and video."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from robot_video_dataset import RobotVideoDataset
from editor_probe import write_video
from probe import marker


def make(root,mode):
    root.mkdir(parents=True,exist_ok=True)
    (root/"dataset_index.csv").write_text("path\ntrial_000\n")
    episode=root/"trial_000"
    episode.mkdir()
    with h5py.File(episode/"data.h5","w") as f:
        f["cameras/top"]="top.mp4"
        f["cameras/wrist"]="wrist.mp4"
        f["trajectory/observation/robot_state/cartesian_position"]=np.zeros((41,6),np.float32)
        f["trajectory/observation/robot_state/gripper_position"]=np.zeros((41,1),np.float32)
        actions=np.zeros((41,6),np.float32)
        actions[:,0]=np.arange(41)
        f["trajectory/action/cartesian_position"]=actions
        f["trajectory/action/gripper_position"]=np.zeros((41,1),np.float32)
    for camera in ["top","wrist"]:
        ids=list(range(41))
        if camera=="wrist" and mode=="interior_drop":
            ids.remove(10)
        elif camera=="wrist" and mode=="tail_drop":
            ids.pop()
        elif camera=="wrist" and mode=="count_neutral":
            ids[10:12]=ids[10:12][::-1]
        path=episode/(camera+".mp4")
        path.touch()
        write_video(path,ids)


def transform(rgb):
    data=torch.from_numpy(rgb.copy()).permute(3,0,1,2).float()
    return data/255,data


def run(root):
    result={}
    for mode in ["clean","interior_drop","tail_drop","count_neutral"]:
        path=root/mode
        if not path.exists(): make(path,mode)
        ds=RobotVideoDataset(s3_prefix=str(path.resolve()),cameras=["^top$","^wrist$"],
                             dataset_name="synthetic",embodiment_name="synthetic",
                             raw_fps=30,fps=30,frames_per_clip=16,min_length_to_drop=16,
                             transform=transform,action_source="action_key",action_key_layout="droid_cart",pad_size=7)
        out=[]
        for seed in range(20):
            np.random.seed(seed)
            try:
                batch=ds[0]
                images=batch[0]; actions=batch[2]; mask=batch[5]
                valid=[]
                for i in range(len(mask)):
                    if not mask[i]: continue
                    act=int(actions[i,0])
                    views=[marker(images[:,j,i]) for j in range(2)]
                    valid.append({"action":act,"pictures":views,"matches":views==[act,act]})
                out.append({"seed":seed,"start":int(batch[8]),"returned_index":int(batch[-1]),"valid":len(valid),
                            "wrong":sum(not v["matches"] for v in valid),
                            "top_wrong":sum(v["pictures"][0]!=v["action"] for v in valid),
                            "wrist_wrong":sum(v["pictures"][1]!=v["action"] for v in valid)})
            except Exception as e:
                out.append({"seed":seed,"error":type(e).__name__,"message":str(e)[:300]})
        result[mode]=out
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fixtures",type=Path);p.add_argument("result",type=Path)
    a=p.parse_args();a.result.write_text(json.dumps(run(a.fixtures),indent=2)+"\n")
