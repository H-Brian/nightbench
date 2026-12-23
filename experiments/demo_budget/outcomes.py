import csv
import statistics
from collections import defaultdict
import sys
groups=defaultdict(dict)
for row in list(csv.reader(open(sys.argv[1] if len(sys.argv)>1 else 'paired.csv')))[1:]:
    seed,d,mm,n,i,dist,hit=row
    g=groups[int(d),int(mm)]
    assert (seed,i) not in g and int(hit)==int(float(dist)<=20)
    g[seed,i]=(int(hit),float(dist),int(n))
assert len(groups)==15
print('delay_ms feedback_mm successes median_mm exact_offsets gains losses per_seed')
for (d,mm),g in groups.items():
    base=groups[d,0]
    assert g.keys()==base.keys()==groups[0,0].keys() and len(g)==384
    diff=[g[k][0]-base[k][0] for k in g]
    print(d*50,mm,sum(x[0] for x in g.values()),round(statistics.median(x[1] for x in g.values()),2),
          sum(x[2] for x in g.values())//128 if mm else '-',diff.count(1),diff.count(-1),
          [sum(x[0] for k,x in g.items() if k[0]==str(seed)) for seed in sorted({k[0] for k in g})])
