"""Additional control. Rotate the starting phase across demonstrations."""
import train as t

def phase(data,seed):
    for k in (20,10,4,2):
        stride=40//k
        idx=t.np.arange(len(data))[:,None]%stride+t.np.arange(k)*stride
        yield 'phase',k,data[t.np.arange(len(data))[:,None],idx].reshape(-1,5)

def worker(seed):
    t.select=phase
    return t.run(seed)

if __name__=='__main__':
    with t.ProcessPoolExecutor(3) as pool, open('phase.csv','w') as f:
        out=t.csv.writer(f,lineterminator='\n')
        out.writerow('seed method frames layout mm'.split())
        for rows in pool.map(worker,[71,72,73]):
            out.writerows(rows)
