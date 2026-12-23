"""Independent aggregate checks and compact summary of the decision rule."""
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'results.csv')))
index = {(r['seed'],r['dataset'],r['method'],r['condition']):r for r in rows}
assert len(index)==len(rows)==3*7*(5+5+6+6)
for (seed,k,m,c),r in index.items():
    h = list(map(int,r['first_offset_histogram_0_to_23'].split()))
    assert len(h)==24 and sum(h)==int(r['alerts'])<=int(r['n'])
    if sum(h):
        assert float(r['median_offset_frames'])==statistics.median(
            t for t,v in enumerate(h) for _ in range(v))
    if k=='all':
        pieces=[index[seed,d,m,c] for d in (['10'] if c=='tail' else ['4','5','10'])]
        for col in ['n','alerts','additional']:
            assert sum(int(p[col] or 0) for p in pieces)==int(r[col] or 0)
        assert h==[sum(x) for x in zip(*(map(int,p['first_offset_histogram_0_to_23'].split())
                                          for p in pieces))]
controls=['unchanged','pause','tail']
faults=['freeze','late3','late8']
for seed in ['20261223','73','991']:
    print(seed,*(controls+faults),'| median hit delay (frames) | eligible controls')
    simple=[]
    new=[]
    for m in ['five','repeat','moving_repeat','lag','tracking','rockad','random_adapt']:
        group=[index[seed,'all',m,c] for c in controls+faults]
        rates=[int(r['alerts'])/int(r['n']) for r in group]
        ok=max(rates[:3])<=.05
        print(m,*[int(r['alerts']) for r in group],'|',
              *[r['median_offset_frames'] or '-' for r in group[3:]],'|',ok)
        if ok:
            if m in ['rockad','random_adapt']:
                if min(rates[3:])>=.80:
                    new.append((m,statistics.mean(rates[3:])))
            else:
                simple.append(statistics.mean(rates[3:]))
    print('Advance:',[m for m,x in new if simple and x>=max(simple)+.10])

by_method={}
for r in csv.DictReader(open('steady.csv')):
    key=(r['method'],r['lag'])
    a,b,c,d,e,f=[int(r[col]) for col in ['n','abrupt','already_delayed','abrupt_only','steady_only','abrupt_at_onset']]
    orig=index['20261223',r['dataset'],key[0],'late'+key[1]]
    assert int(orig['alerts'])==b and int(orig['n'])==a
    assert b-d==c-e and 0<=d<=b and 0<=e<=c
    assert int(orig['first_offset_histogram_0_to_23'].split()[0])==f
    by_method[key]=[u+v for u,v in zip(by_method.get(key,[0]*6),[a,b,c,d,e,f])]
assert len(by_method)==14
for key,values in by_method.items():
    assert values[0]==96
    print(key,values)
