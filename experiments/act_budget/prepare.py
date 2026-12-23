"""Decode the same pinned recordings as compress_pick into 32px RGB arrays."""
import sys, os, time
from pathlib import Path
import numpy as np
import av
import pyarrow.parquet as pq
here=Path.cwd()
os.chdir('../compress_pick')
sys.path.insert(0,str(Path.cwd()))
import fetch
t=time.perf_counter()
records=[]
for j in range(12):
    key=f'chunk-000/file-{j:03d}'
    table=pq.read_table(f'cache/data/{key}.parquet')
    with av.open(f'cache/videos/observation.images.wrist/{key}.mp4') as v:
        v.streams.video[0].thread_count=4
        frames=[]
        for i,f in enumerate(v.decode(video=0)):
            assert abs(float(f.pts*f.time_base)-i/30)<.0001
            frames.append(f.reformat(width=32,height=32,format='rgb24',interpolation='AREA').to_ndarray())
    assert len(frames)==len(table)
    off=0
    for ep in pq.read_table(f'cache/meta/episodes/{key}.parquet').to_pylist():
        n=ep['length']
        seg=table.slice(off,n)
        assert np.array_equal(seg['frame_index'].to_numpy(),np.arange(n))
        assert seg['episode_index'].unique().to_pylist()==[ep['episode_index']]
        assert abs(ep['videos/observation.images.wrist/from_timestamp']-off/30)<.0001
        if ep['tasks']==['Pick a pen.'] and not seg['is_intervention'].to_numpy().any():
            eid=ep['episode_index']
            np.savez(here/f'{eid}.npz',im=np.array(frames[off:off+n]),s=np.stack(seg['observation.state'].to_numpy()),a=np.stack(seg['action'].to_numpy()))
            records.append(eid)
        off+=n
    assert off==len(table)
assert len(records)==88 and sorted(set(records))==records
np.savetxt(here/'episodes.txt',records,fmt='%d')
print(time.perf_counter()-t)
