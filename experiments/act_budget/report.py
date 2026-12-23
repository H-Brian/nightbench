"""Summarize three seeds, pairing test attempts across all runs."""
import numpy as np
import json
from pathlib import Path

def summarize():
    samples=np.random.default_rng(1129).integers(28,size=(10000,28))
    ids=np.loadtxt('episodes.txt',dtype=int)
    assert len(set(ids))==len(ids)==88
    for name in ('full','state','quarter','rotate','equal','early'):
        runs=[json.loads(Path(f'{name}-{seed}.json').read_text()) for seed in (11,22,33)]
        scores=np.array([x['scores'] for x in runs])
        assert scores.shape==(3,40,4) and (scores[:,:,0]==ids[48:]).all()
        assert np.isfinite(scores).all()
        test=scores[:,12:,1:]
        if name=='full':
            ref=test[:,:,0]
        diff=test[:,:,0]-ref
        ci=np.percentile(diff.mean(0)[samples].mean(1),[2.5,97.5])
        print(name,runs[0]['n'],runs[0]['steps'],
            *[round(float(np.median([x[k] for x in runs])),2) for k in ['seconds','peak_mib']],
            *np.round(test.mean((0,1)),5),round(float(100*diff.mean()/ref.mean()),2),
            *np.round(ci,5),'per seed',*np.round(test[:,:,0].mean(1),5))
if __name__=='__main__':
    summarize()

def compare_short():
    def read(mode):
        return np.array([json.loads(Path(f'{mode}-{seed}.json').read_text())['scores']
                         for seed in (11,22,33)])[:,:,1]
    early=read('early')
    idx=np.random.default_rng(908).integers(28,size=(10000,28))
    for mode in ['full','early','quarter','rotate','equal','state']:
        x=read(mode)
        delta=(x[:,12:]-early[:,12:]).mean(0)
        print(mode,'validation',round(float(x[:,:12].mean()),5),
              'test minus early',round(float(delta.mean()),5),
              *np.round(np.percentile(delta[idx].mean(1),[2.5,97.5]),5))

if __name__=='__main__':
    compare_short()
