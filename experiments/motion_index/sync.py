"""Run from experiments/motion_index. See SYNC.md."""
from hashlib import sha256
from pathlib import Path
import csv
import numpy as np
import pyarrow.parquet as pq
from real import load

for f,h in [('front.mp4','be4326331ef7c94d7a6696b332ce8cac743c1ddd66ab624ec1f58645671cd013'),
            ('ep.parquet','57e34f0453b94a8acd91a90526281e85b616939366227d7ad8f517a81d247617')]:
    assert sha256(Path(f).read_bytes()).hexdigest()==h
frames=np.memmap('gray.bin',dtype='uint8',mode='r').reshape(50299,3072)
clips,_=load(10)
with open('10.map') as f:
    parent={int(r['sub_episode']):int(r['source_episode']) for r in csv.DictReader(f)}
groups=[[],[]]
blocks=[]
for i,r in enumerate(pq.read_table('ep.parquet').to_pylist()):
    x=clips[i]
    assert i==r['episode_index']
    if len(x)<100:
        continue
    key='videos/observation.images.front/'
    a,b=[round(30*r[key+k+'_timestamp']) for k in ['from','to']]
    assert b-a==len(x)+50 and r[key+'file_index']==0
    visual=np.abs(np.diff(frames[a:b-50].astype(float),axis=0)).mean(axis=1)
    speed=np.linalg.norm(np.diff(x,axis=0).reshape(len(x)-1,2,6),axis=2)
    if parent[i]>=20:
        blocks.append((parent[i]-20)//5)
    groups[int(parent[i]>=20)].append(np.column_stack((speed,visual)))

pairs=[(0,1),(0,2),(1,2)]
lags=np.arange(-16,17)
def curves(x,shift):
    # Positive shift gives older samples. Fixed interior excludes all boundaries.
    t=np.arange(24,len(x)-24)
    def norm(v):
        v=v-v.mean(axis=-1,keepdims=True)
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
    return np.array([norm(x[t-shift[i],i]) @
                     norm(x[t+lags[:,None]-shift[j],j]).T for i,j in pairs])

zero=np.zeros(3,int)
cal=np.mean([curves(x,zero) for x in groups[0]],axis=0)
base=lags[6:-6][cal[:,6:-6].argmax(axis=1)]
names=['joint','command','camera']
print('calibration',len(groups[0]),'test',len(groups[1]),'base',base,file=__import__('sys').stderr)
def options(steps):
    return [zero]+[np.eye(3,dtype=int)[i]*s for i in range(3) for s in steps if s]
hyp=np.array(options(range(-10,11)))
index=np.array([base[k]+hyp[:,j]-hyp[:,i]+16 for k,(i,j) in enumerate(pairs)])
assert index.min()>=0 and index.max()<len(lags)
print('target,shift_frames,method,n,exact,within_one,mae_ms')
for truth in options([-8,-3,3,8]):
    target=names[np.argmax(abs(truth))] if truth.any() else 'unchanged'
    real=truth.sum()
    scores=np.array([curves(x,truth)[np.arange(3)[:,None],index] for x in groups[1]])
    assert np.isfinite(scores).all()
    if "--pool" in __import__("sys").argv:
        assert set(blocks)==set(range(6))
        scores=np.array([scores[np.array(blocks)==j].mean(axis=0) for j in range(6)])
    for method,k in [('joint_command',0),('joint_camera',1),('fusion',None)]:
        if k is not None:
            # Pair baseline is told which channel to estimate against the joint reference.
            ch=k+1
            if truth.any() and not truth[ch]:
                continue
            choices=np.flatnonzero((hyp[:,ch]!=0)|(~hyp.any(axis=1)))
            pred=hyp[choices[scores[:,k,choices].argmax(axis=1)]]
        else:
            pred=hyp[scores.mean(axis=1).argmax(axis=1)]
        err=abs(pred-truth).sum(axis=1)
        print(target,real,method,len(err),sum(err==0),sum(err<=1),round(err.mean()*1000/30,2),sep=',')
