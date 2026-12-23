import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import av,csv
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesRegressor
from pathlib import Path

def decode(j):
    key=f'chunk-000/file-{j:03d}'
    t=pq.read_table(f'cache/data/{key}.parquet')
    with av.open(f'cache/videos/observation.images.wrist/{key}.mp4') as v:
        v.streams.video[0].thread_count=3
        frames=[]
        for i,frame in enumerate(v.decode(video=0)):
            assert abs(float(frame.pts*frame.time_base)-i/30)<.0001
            frames.append(frame.reformat(width=8,height=8,format='rgb24',interpolation='AREA').to_ndarray().flatten())
    assert len(frames)==len(t)
    off=0
    for ep in pq.read_table(f'cache/meta/episodes/{key}.parquet').to_pylist():
        n=ep['length']
        seg=t.slice(off,n)
        assert np.array_equal(seg['frame_index'].to_numpy(),np.arange(n))
        assert seg['episode_index'].unique().to_pylist()==[ep['episode_index']]
        assert abs(ep['videos/observation.images.wrist/from_timestamp']-off/30)<.0001
        if ep['tasks']==['Pick a pen.'] and not seg['is_intervention'].to_numpy().any():
            state=np.stack(seg['observation.state'].to_numpy())
            yield ep['episode_index'],np.hstack((state,frames[off:off+n])),np.stack(seg['action'].to_numpy())-state
        off+=n
    assert off==len(t)

def run():
    data=[r for j in range(12) for r in decode(j)]
    assert len(data)==88 and sorted(set(r[0] for r in data))==[r[0] for r in data]
    scale=np.vstack([y for _,_,y in data[:48]]).std(axis=0)
    print('scale',scale,flush=True)
    assert (scale>0).all()
    def test(mode,p,leaf,valid=False):
        xs,ys=[],[]
        rng=np.random.default_rng(712)
        for _,x,y in data[:48]:
            n=len(x)
            k=round(n*p/100)
            idx=np.sort(rng.permutation(n)[:k]) if mode=='random' else np.rint(np.linspace(0,n-1,k)).astype(int)
            xs.append(x[idx])
            ys.append(y[idx]/scale)
        X=np.vstack(xs)
        cols=6 if mode=='state' else X.shape[1]
        if mode!='zero':
            model=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=leaf,max_features=.25,n_jobs=4,random_state=709)
            model.fit(X[:,:cols],np.vstack(ys))
        rows=[]
        for i,x,y in (data[48:60] if valid else data[60:]):
            pred=0 if mode=='zero' else model.predict(x[:,:cols])*scale
            err=np.abs(y-pred)
            rows.append(['val' if valid else 'test',mode,p,leaf,len(X),i,(err/scale).mean(),err[:,-1].mean()])
        print(rows[0][:5],np.mean([r[-2] for r in rows]),flush=True)
        return rows
    with open('wrist.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('split method percent leaf pairs episode normalized_mae jaw_mae'.split())
        val={}
        for leaf in [1,5,20]:
            r=test('full',100,leaf,True)
            w.writerows(r)
            val[leaf]=np.mean([a[-2] for a in r])
        leaf=min(val,key=val.get)
        for m,p in [('full',100),('zero',100),('state',100)]+[(m,p) for p in [50,25,10,5] for m in ('random','uniform')]:
            w.writerows(test(m,p,leaf))
            f.flush()
if __name__=='__main__':
    run()
