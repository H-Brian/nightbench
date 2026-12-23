"""Offline command prediction on the SYNC.md split. Run from this directory."""
import csv
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from real import load

assert sha256(Path('ep.parquet').read_bytes()).hexdigest()=='57e34f0453b94a8acd91a90526281e85b616939366227d7ad8f517a81d247617'
video=np.memmap('gray.bin',dtype='uint8',mode='r').reshape(50299,48,64)
clips,_=load(10)
with open('10.map') as f:
    parents={int(r['sub_episode']):int(r['source_episode']) for r in csv.DictReader(f)}
candidates=np.array([0]+[i for i in range(-10,11) if i])
conditions=['clean','early8','early3','late3','late8','mixed']
rng=np.random.default_rng(42)
mixed=dict(zip(range(20,50),rng.permutation(np.tile([-8,-3,0,3,8],6))))

def offsets(x):
    # Frozen calibration from SYNC.md on parents 0..19. Joint speed peaks
    # three frames after command speed in the reference export.
    state,action=np.linalg.norm(np.diff(x,axis=0).reshape(-1,2,6),axis=2).T
    t=np.arange(24,len(state)-24)
    def norm(v):
        v=v-v.mean(axis=-1,keepdims=True)
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
    return np.array([candidates[np.argmax(norm(action[t+candidates[:,None]-3-d])@norm(state[t]))]
                     for d in shifts])

features=[]
labels=[]
source=[]
correct=[]
for i,r in enumerate(pq.read_table('ep.parquet').to_pylist()):
    x=clips[i]
    p=parents[i]
    if p<20 or len(x)<100:
        continue
    assert i==r['episode_index']
    start=round(r['videos/observation.images.front/from_timestamp']*30)
    shifts=np.array([0,-8,-3,3,8,mixed[p]])
    est=offsets(x)
    if "--guard" in sys.argv:
        est[np.abs(est)<=1]=0
    correct.append(est==shifts)
    t=np.arange(20,len(x)-20)
    s=x[t,:6]
    # Current joint state, three causal differences, and 8 by 6 visual grid.
    visual=video[start+t].reshape(len(t),6,8,8,8).mean(axis=(2,4)).reshape(len(t),48)
    features.append(np.column_stack([s]+[s-x[t-h,:6] for h in [1,3,6]]+[visual]))
    source.extend([p]*len(t))
    targets=[]
    for d,e in zip(shifts,est):
        # Observed command at u is the original command at u-d.
        observed=np.roll(x[:,6:],d,axis=0)
        assert np.array_equal(observed[t+d],x[t,6:])
        assert np.array_equal(observed[t+e],x[t+e-d,6:])
        targets.extend([observed[t]-s,observed[t+e]-s])
    labels.append(np.stack(targets,axis=1))
X=np.vstack(features)
Y=np.concatenate(labels)
P=np.array(source)
assert len(correct)==76 and len(set(P))==30
print('frames',len(P),'exact',np.sum(correct,axis=0),file=sys.stderr)
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['model','condition','fold','parents','original_mae','shifted_mae','corrected_mae','improved_parents'])
for fold in range(5):
    test=(P-20)//6==fold
    train=~test
    assert set(P[test]).isdisjoint(P[train])
    y=Y[train].reshape(train.sum(),-1)
    truth=Y[test,0]
    def report(model,pred):
        err=np.abs(pred.reshape(len(truth),-1,6)-truth[:,None,:]).mean(axis=2)
        per=np.array([err[P[test]==p].mean(axis=0) for p in np.unique(P[test])])
        mean=per.mean(axis=0)
        for j,c in enumerate(conditions):
            out.writerow([model,c,fold,len(per),*[round(float(mean[m]),8) for m in [0,2*j,2*j+1]],
                          sum(per[:,2*j+1]<per[:,2*j]-1e-9)])
    for width in [24,72]:
        scale=StandardScaler().fit(X[train,:width])
        a,b=[np.column_stack([scale.transform(X[idx,:width]),np.ones(idx.sum())]) for idx in [train,test]]
        penalty=np.eye(a.shape[1])*10
        penalty[-1,-1]=0
        report('ridge'+str(width),b@np.linalg.solve(a.T@a+penalty,a.T@y))
        if width==24:
            ids=NearestNeighbors(n_neighbors=10,algorithm='brute').fit(a).kneighbors(b,return_distance=False)
            report('neighbors',y[ids].mean(axis=1))
