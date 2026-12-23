"""CPU timing baseline. Run beside a checkout of Nightbench experiments/bin_checks."""
from pathlib import Path
import sys, csv, json
import numpy as np
root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'bin_checks'))
import run as sim
from run import b

def first(mask):
    return int(np.argmax(mask)) if mask.any() else -1

def stable(mask,n):
    return np.convolve(mask.astype(int),np.ones(n),'valid')==n

def score(trace):
    x,y,z,dx,dy,dz,speed,spin = np.array(trace).T
    ok = ((abs(x)+dx<=.05)&(abs(y)+dy<=.05)&(abs(z-dz)<=.001)&(speed<.02)&(spin<.5))
    # First 200 ms stable interval. Offline onset, not confirmation time.
    truth = first(stable(ok,13))
    out = dict(truth=truth)
    # Ideal tracked center in orthographic views, rounded to 1 mm pixels.
    for view,axes in [('top',[x,y]),('paired',[x,y,z])]:
        pts = np.rint(np.array(axes)*1000)
        position = (abs(pts[:2])<=37.5).all(axis=0)
        if view=='paired':
            position &= abs(pts[2]-12.5)<=2
        quiet = (np.abs(np.diff(pts,axis=1))<=1).all(axis=0)
        out[view]=first(stable(position,13)&stable(quiet,12))
    return out

def main():
    rows=[]
    b.connect(b.DIRECT)
    original=sim.summarize
    sim.summarize=score
    try:
        for i,s in enumerate(sim.starts()):
            rows.extend(sim.trial(480,i,s))
    finally:
        b.disconnect()
        sim.summarize=original
    with open('timing.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for eng in ('MJ','PB'):
        cases=[r for r in rows if r['engine']==eng]
        for method in ('top','paired'):
            hits=[r[method]-r['truth'] for r in cases if min(r[method],r['truth'])>=0]
            print(eng,method,'matched',len(hits),'false',sum(r['truth']<0<=r[method] for r in cases),
                  'miss',sum(r[method]<0<=r['truth'] for r in cases),
                  'median abs ms',np.median(np.abs(hits))*1000/60,'early > 100 ms',sum(d< -6 for d in hits))
    bowls=json.loads((root/'review_timing/results/timing.json').read_text())['rows']
    for y in (0,1):
        events=[first(np.array(r['grid'])>0) for r in bowls if r['y']==y]
        print('bowls',y,len(events),'absent',events.count(-1),'already positive',events.count(0),'later',sum(t>0 for t in events))
if __name__=='__main__':
    main()
