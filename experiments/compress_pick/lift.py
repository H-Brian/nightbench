import os,sys,csv
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,'../pickup_handoffs')
import bench,source
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def thin(y,k,method):
    rng=np.random.default_rng(int(method.split('-')[1]) if '-' in method else 721)
    out=y.copy()
    for i,row in enumerate(y):
        if method=='uniform':
            idx=np.rint(np.linspace(0,210,k)).astype(int)
        elif method.startswith('random'):
            idx=np.sort(np.r_[0,rng.permutation(np.arange(1,210))[:k-2],210])
        else:
            keep={0,149,150,210}
            while len(keep)<k:
                gap,a=max((b-a,a) for a,b in zip(sorted(keep),sorted(keep)[1:]))
                keep.add(a+gap//2)
            idx=sorted(keep)
        assert len(set(idx))==k
        for j in range(row.shape[1]):
            out[i,:,j]=np.interp(np.arange(211),idx,row[idx,j])
    return out

def evaluate(job):
    name,k,band,first,n=job
    x,y,_=bench.fit(source.source(),range(50))
    if name not in ('full','validation'):
        y=thin(y,k,name)
    env=bench.make()
    rows=[]
    for seed in range(first,first+n):
        _,t=bench.play(env,(x,y,band),seed)
        rows.append([name,k,band,seed,int(t[-10:,1].all()),float(t[-10:,0].min())])
    env.close()
    print(name,k,band,sum(r[4] for r in rows),flush=True)
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool,open('lift.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('method k band seed success min_height'.split())
        val=list(pool.map(evaluate,[('validation',211,b,930000,24) for b in [.047,.025,.075]]))
        for rows in val: writer.writerows(rows)
        b=max(val,key=lambda rows:sum(r[4] for r in rows))[0][2]
        tests=[('full',211,b,940000,128)]+[(m,k,b,940000,128) for k in (106,53,21,11) for m in ('uniform','random','event')]
        for rows in pool.map(evaluate,tests):writer.writerows(rows)
