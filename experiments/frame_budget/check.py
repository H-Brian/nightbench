import csv, gzip
from statistics import mean
with gzip.open("samples.csv.gz","rt") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len({tuple(r[k] for k in ('source','scene','k','method')) for r in rows})
for k in ('4','8','16'):
    for method in ('uniform','front','motion','novelty'):
        print(k,method,end=' ')
        for src in ('MJ','PB','MJdelay','PBdelay','bowl'):
            sub=[r for r in rows if r['source']==src and r['method']==method and r['k']==k]
            assert len(sub)=={'MJ':128,'PB':128,'bowl':67,'MJdelay':90,'PBdelay':85}[src]
            for r in sub:
                idx=list(map(int,r['indices'].split()))
                assert len(set(idx))==int(k) and min(idx)==0 and max(idx)==(20 if src=='bowl' else 59)
                if src!='bowl' and int(r['onset'])>=0:
                    assert int(r['gap'])==min(abs(j-int(r['onset'])) for j in idx)
            g=[int(r['gap']) for r in sub if int(r['onset'])>=0]
            if src=='bowl':
                print('retained',sum(j>=0 for j in g),'late gap',[r['gap'] for r in sub if int(r['onset'])>0])
            else:
                print(src,len(g),round(mean(g)*1000/60,1),sum(j>3 for j in g),end=' ')
