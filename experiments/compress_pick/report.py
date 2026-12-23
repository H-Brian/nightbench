import csv
from collections import defaultdict
import numpy as np

def compare(path):
    groups=defaultdict(dict)
    lift=path!='wrist.csv'
    for r in csv.DictReader(open(path)):
        if r.get('split','test')!='test' or r['method']=='validation':
            continue
        key=(r['method'],int(r['k' if lift else 'percent']))
        i=int(r['seed' if lift else 'episode'])
        assert i not in groups[key]
        groups[key][i]=[float(r['success']),0.] if lift else [float(r['normalized_mae']),float(r['jaw_mae'])]
    assert len(groups)=={'lift.csv':13,'repeat.csv':6,'wrist.csv':11}[path]
    baseline=groups['full',211 if lift else 100]
    assert len(baseline)=={'lift.csv':128,'repeat.csv':96,'wrist.csv':28}[path]
    a=np.array(list(baseline.values()))
    rng=np.random.default_rng(408)
    idx=rng.integers(len(a),size=(10000,len(a)))
    for key,group in groups.items():
        assert set(group)==set(baseline)
        b=np.array([group[i] for i in baseline])
        assert np.isfinite(b).all()
        d=b[:,0]-a[:,0]
        if lift:
            print(*key,int(b[:,0].sum()),int((d>0).sum()),int((d<0).sum()),end=' ')
            d*=100
        else:
            print(*key,round(b[:,0].mean(),4),round(b[:,1].mean(),3),end=' ')
        print(*np.round([d.mean(),*np.percentile(d[idx].mean(axis=1),[2.5,97.5])],4))
if __name__=='__main__':
    compare('lift.csv')
    compare('repeat.csv')
    compare('wrist.csv')
