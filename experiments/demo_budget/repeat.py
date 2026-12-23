"""Follow-up on all two-frame rules, six new fits, 64 new shared starts."""
import train as t
from stagger import phase
orig=t.select
layouts=t.env.layouts

def two(data,seed):
    for rule in (orig,phase):
        for item in rule(data,seed):
            if item[1] in (40,2):
                yield item

def worker(seed):
    t.select=two
    t.env.layouts=lambda s,n: layouts(91822,64) if s==81223 else layouts(s,n)
    return t.run(seed)

if __name__=='__main__':
    with t.ProcessPoolExecutor(4) as pool, open('repeat.csv','w') as f:
        out=t.csv.writer(f,lineterminator='\n')
        out.writerow('seed method frames layout mm'.split())
        for rows in pool.map(worker,range(101,107)):
            out.writerows(rows)
