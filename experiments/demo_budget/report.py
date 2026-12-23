import csv,sys,gzip
from pathlib import Path
repeat='--repeat' in sys.argv
n,m,first=(6,64,101) if repeat else (3,128,71)
import numpy as np
D={}
for path in (('repeat.csv',) if repeat else ('trials.csv','phase.csv')):
  with (open(path) if Path(path).exists() else gzip.open(path+'.gz','rt')) as f:
    for r in list(csv.reader(f))[1:]:
        seed,name,k,i,mm=r
        a=D.setdefault((name,int(k)),np.full((n,m),np.nan))
        j=int(seed)-first
        assert np.isnan(a[j,int(i)])
        a[j,int(i)]=float(mm)
assert len(D)==(4 if repeat else 16) and all(np.isfinite(x).all() for x in D.values())
base=D['full',40]<=20
idx=np.random.default_rng(298).integers(m,size=(10000,m))
print('method frames hits10 hits20 hits30 median_mm gains losses delta_pp interval95 seed_hits20')
for (name,k),d in D.items():
    hit=d<=20
    diff=(hit.astype(float)-base).mean(axis=0)*100
    lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
    print(name,k,*[(d<=t).sum() for t in [10,20,30]],round(np.median(d),2),
          (hit&~base).sum(),(base&~hit).sum(),round(diff.mean(),1),
          (round(lo,1),round(hi,1)),*hit.sum(axis=1))
