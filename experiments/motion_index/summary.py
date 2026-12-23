import csv
import numpy as np
rows=list(csv.DictReader(open(__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'learning.csv')))
assert len(rows)==90
for model in ['ridge24','ridge72','neighbors']:
    for c in ['clean','early8','early3','late3','late8','mixed']:
        g=[r for r in rows if r['model']==model and r['condition']==c]
        assert len(g)==5 and sum(int(r['parents']) for r in g)==30
        a,b,d=[np.mean([float(r[k]) for r in g]) for k in ['original_mae','shifted_mae','corrected_mae']]
        print(model,c,round(a,5),round(b,5),round(d,5),round(100*(b/a-1),2),round(100*(d/a-1),2),sum(int(r['improved_parents']) for r in g))
