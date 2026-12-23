"""Run from this folder with OPENBLAS_NUM_THREADS=1 python real.py"""
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq

pins = json.loads(Path('../../examples/continuity.json').read_text())
def get(name):
    pin = next(p for p in pins if p['file'] == name)
    path = Path(name)
    if not path.exists():
        path.write_bytes(urlopen(pin['url'],timeout=120).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256']
    return path

def load(k):
    t = pq.read_table(get(f'{k}.parquet'))
    x = np.column_stack([np.stack(t[key].to_pylist()) for key in ('observation.state','action')])
    assert np.isfinite(x).all()
    ids = t['episode_index'].to_numpy()
    clips = [x[ids==i] for i in range(ids.max()+1)]
    for i,c in enumerate(clips):
        assert np.array_equal(t['frame_index'].to_numpy()[ids==i],np.arange(len(c)))
    labels = {}
    fields = ('sub_episode','source_episode','source_start','source_end') if k==10 else (
        'episode_index','parent_episode_index','source_start_frame','source_end_frame_exclusive')
    with get(f'{k}.map').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            i,p,a,b = [int(row[key]) for key in fields]
            assert i not in labels
            labels[i] = p,a,b
            if k==10:
                assert np.all(clips[i][-51:]==clips[i][-1])
                clips[i] = clips[i][:-50]
            assert len(clips[i])==b-a
    assert set(labels)==set(range(len(clips)))
    pairs=[]
    for p in sorted(set(v[0] for v in labels.values())):
        group=sorted((i for i in labels if labels[i][0]==p),key=lambda i:labels[i][1])
        pairs.extend(zip(group,group[1:]))
    return clips,np.array(pairs)

def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>0)
    return x/norm

def compare(k,test,query,bank,owners,truth,exclude=None):
    bank,query=unit(np.array(bank)),unit(np.array(query))
    d=bank.shape[1]
    starts=np.flatnonzero(np.r_[True,np.diff(owners)!=0])
    names=np.array(owners)[starts]
    def evaluate(method,b):
        scores=np.maximum.reduceat(query@unit(b).T,starts,axis=1)
        if exclude is not None:
            scores[names[None,:]==exclude[:,None]]=-np.inf
        ranked=names[np.argsort(-scores,axis=1,kind='stable')]
        hit=ranked[:,0]==truth
        five=(ranked[:,:5]==truth[:,None]).any(axis=1)
        accepted=scores.max(axis=1)>=.95
        # Exploratory ratio check. Require a unique winner at most half
        # as far away in cosine distance as the second candidate.
        def separated():
            second, first = np.sort(scores, axis=1)[:,-2:].T
            return (first>second) & ((1-first) <= .5*(1-second))
        confident = separated()
        scores[names[None,:]==truth[:,None]]=-np.inf
        print(k,test,method,len(hit),hit.sum(),five.sum(),(hit&accepted).sum(),
              (scores.max(axis=1)>=.95).sum(),
              (hit&confident).sum(),(~hit&confident).sum(),separated().sum(),sep=',')
    evaluate('float',bank)
    for seed in range(-1,5):
        if seed<0:
            rot=np.eye(d,dtype='float32')
            levels=[-1.5,-.5,.5,1.5]
        else:
            q,r=np.linalg.qr(np.random.default_rng(seed).normal(size=(d,d)))
            rot=(q*np.sign(np.diag(r))).astype('float32')
            levels=[-1.5104,-.4528,.4528,1.5104]
        levels=np.array(levels)/np.sqrt(d)
        codes=np.searchsorted((levels[1:]+levels[:-1])/2,bank@rot)
        packed=np.packbits(((codes[:,:,None]>>[1,0])&1).astype('uint8').reshape(len(bank),-1),axis=1)
        recovered=np.unpackbits(packed,axis=1,count=d*2).reshape(len(bank),d,2)@np.array([2,1])
        assert np.array_equal(codes,recovered)
        evaluate('uniform' if seed<0 else f'rot{seed}',(levels[recovered]@rot.T).astype('float32'))

if __name__ == "__main__":
    print('dataset,test,method,n,first,five,correct_first_at_095,wrong_when_target_removed_at_095,ratio_correct,ratio_wrong,ratio_absent_accept')
    for k in (4,5,10):
        clips,pairs=load(k)
        for w,stride in [(32,4),(8,2)]:
            bank,owners,queries,truth=[],[],[],[]
            for i,c in enumerate(clips):
                for j in range(0,len(c)-w+1,stride):
                    bank.append(c[j:j+w].flatten())
                    owners.append(i)
                if len(c)>=w+stride:
                    j=((len(c)-w-stride)//(2*stride))*stride+stride//2
                    queries.append(c[j:j+w].flatten())
                    truth.append(i)
            compare(k,f'crop{w}',queries,bank,owners,np.array(truth))
        src,dst=pairs.T
        for w in (1,8):
            compare(k,f'next{w}',[clips[i][-w:].flatten() for i in src],
                    [c[:w].flatten() for c in clips],np.arange(len(clips)),dst,src)
