"""Recount the paired comparisons with the standard library."""
import csv
with open('results.csv') as f:
    rows = list(csv.DictReader(f))
D = {(int(r['hz']),r['engine'],int(r['scene'])):
     {k:float(v) for k,v in r.items() if k!='engine'} for r in rows}
assert len(D)==len(rows)==512

def positive(r,key):
    return r[key]>0

for hz in (480,960):
    print('Hz',hz)
    for engine in ('MJ','PB'):
        cases = [D[hz,engine,i] for i in range(128)]
        assert all(r['ref']==1 for r in cases[:16])
        assert all(r['ref']==0 for r in cases[16:32])
        print(engine,'reference passes',sum(int(r['ref']) for r in cases))
        for rule in ('A','B'):
            for mode in ('first','six','end'):
                key = rule+mode
                yes = [r for r in cases if positive(r,key)]
                fp = sum(not r['ref'] for r in yes)
                fn = sum(r['ref'] and not positive(r,key) for r in cases)
                early = '-' if mode=='end' else sum(r[key]<r['floor'] for r in yes if r['floor'])
                print(key,len(yes),fp,fn,early)
        print('A only / B only final',*[sum(r[a+'end']>r[b+'end'] for r in cases)
                                        for a,b in [('A','B'),('B','A')]])
    for key in ('ref','Aend','Bend','Afirst','Bfirst','Asix','Bsix'):
        pairs = [(positive(D[hz,'MJ',i],key),positive(D[hz,'PB',i],key)) for i in range(128)]
        print(key,'MJ only / PB only',pairs.count((True,False)),pairs.count((False,True)))
    for mm in (0,.01,.05,.1):
        def passes(r):
            return (r['clearance']>=-mm/1000 and r['gap']<=.001
                    and r['peak_v']<.02 and r['peak_w']<.5)
        if not mm:
            assert all(passes(r)==r['ref'] for r in D.values())
        print('allowance mm',mm,'flips',sum(passes(D[hz,'MJ',i])!=passes(D[hz,'PB',i])
                                            for i in range(128)))
    for engine in ('MJ','PB'):
        cases = [D[hz,engine,i] for i in range(128)]
        print(engine,'A hits without floor sample',sum(bool(r['Afirst']) and not r['floor'] for r in cases))
        print('B-only strict failures',[(int(r['scene']),round(-r['clearance']*1e6,2))
                                         for r in cases if r['Bend'] and not r['ref']])
