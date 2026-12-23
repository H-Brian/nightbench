"""Run with Python 3.11 and the dependencies of ../bin_checks."""
from pathlib import Path
import csv
import sys
import numpy as np
import json

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'event_timing'))
from pilot import sim, b, score

def choices(x,k):
    # Smooth occupancy around each coordinate, concatenate equal-weight histograms.
    grid = np.arange(-200,251,5)
    hist = np.exp(-.5*((x[:,:,None]-grid)/5)**2)
    hist /= hist.sum(axis=2,keepdims=True)*x.shape[1]
    hist = hist.reshape(len(x),-1)
    past = hist.cumsum(axis=0)[:-1]/np.arange(1,len(x))[:,None]
    novelty = np.linalg.norm(np.sqrt(hist[1:])-np.sqrt(past),axis=1)/np.sqrt(2)
    motion = np.linalg.norm(np.diff(x,axis=0),axis=1)
    for name,power in [('uniform',1),('front',2)]:
        indices = []
        for pos in np.linspace(0,1,k)**power*(len(x)-1):
            indices.append(min(set(range(len(x)))-set(indices),key=lambda i:(abs(i-pos),i)))
        yield name,sorted(indices)
    for name,s in [('motion',motion),('novelty',novelty)]:
        yield name,sorted([0,len(x)-1,*list(1+np.argsort(-s[:-1],kind='stable')[:k-2])])

rows=[]
def measure(source,i,x,t,positive=None):
    for k in (4,8,16):
        for method,idx in choices(x,k):
            assert len(set(idx))==k and idx[0]==0 and idx[-1]==len(x)-1
            valid=idx if positive is None else [j for j in idx if positive[j]]
            gap=min([abs(j-t) for j in valid],default=-1) if t>=0 else -1
            rows.append([source,i,k,method,t,gap,' '.join(map(str,idx))])

def capture(trace):
    return dict(trace=trace)

if __name__=='__main__':
    original=sim.summarize
    sim.summarize=capture
    b.connect(b.DIRECT)
    try:
        for i,start in enumerate(sim.starts()):
            for r in sim.trial(480,i,start):
                tr=r['trace']
                measure(r['engine'],i,np.rint(np.array(tr)[:,:3]*1000),score(tr)['truth'])
                # Exploratory 250 ms delay with a static lead-in, same fixed budget.
                t=score(tr)["truth"]
                if 0<=t<45:
                    pts=np.rint(np.array(tr)[:,:3]*1000)
                    measure(r["engine"]+"delay",i,np.vstack([np.repeat(pts[:1],15,axis=0),pts[:-15]]),t+15)
    finally:
        b.disconnect()
        sim.summarize=original
    for r in json.loads((root/'review_timing/results/timing.json').read_text())['rows']:
        g=np.array(r['grid'])
        measure('bowl',r['idx'],np.clip(g[:,None],-1,1)*100,
                int(np.argmax(g>0)) if max(g)>0 else -1,g>0)
    with open('samples.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('source scene k method onset gap indices'.split())
        writer.writerows(rows)
    import gzip
    Path("samples.csv.gz").write_bytes(gzip.compress(Path("samples.csv").read_bytes(),mtime=0))
