"""Read-only count warning for Robo-JEPA converted data (not identity verification)."""
from pathlib import Path
from decord import VideoReader,cpu
import h5py
import json
import sys


def inspect(root):
    entries={}
    for episode in sorted(root.glob("*/trial_000")):
        with h5py.File(episode/"data.h5","r") as f:
            actions=f["trajectory/action/cartesian_position"].shape[0]
            states=f["trajectory/observation/robot_state/cartesian_position"].shape[0]
            cameras={}
            for camera,item in f["cameras"].items():
                rel=item[()].decode()
                path=episode/(rel if rel.endswith(".mp4") else rel+".mp4")
                with path.open("rb") as file:
                    vr=VideoReader(file,ctx=cpu(0),num_threads=1)
                    count=len(vr);fps=vr.get_avg_fps()
                # The synthetic format defines one image per state, at the same raw rate.
                # Other datasets may use a T+1-state convention; inspect their contract first.
                cameras[camera]={"count":count,"average_fps":fps,"difference_from_states":count-states}
            entries[episode.parent.name]={"actions":actions,"states":states,"camera_info":cameras,
                "warn":any(c["difference_from_states"]!=0 for c in cameras.values())}
    return entries

if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(inspect(Path(sys.argv[1])),indent=2)+"\n")
