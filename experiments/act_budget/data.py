import numpy as np
ids=np.loadtxt('episodes.txt',dtype=int)
def examples(i,mode):
    with np.load(f'{ids[i]}.npz') as d:
        s,a=d['s'],d['a']
        start=np.arange(len(s)-9)
        if mode in ['quarter','rotate']:
            start=start[(i%4 if mode=='rotate' else 0)::4]
        rgb=d['im'][start].reshape(-1,8,4,8,4,3).mean(axis=(2,4)).reshape(-1,192)
        y=a[start[:,None]+np.arange(10)]-s[start,None,:]
        return np.column_stack([s[start],rgb,y.reshape(-1,60)]).astype('f')
if __name__=='__main__':
    assert len(set(ids))==88
    for mode in ['full','quarter','rotate']:
        x=np.vstack([examples(i,mode) for i in range(48)])
        if mode=='full':
            mean=x.mean(0,dtype=float).astype('f')
            std=x.std(0,dtype=float).astype('f').clip(.0001)
            np.savez('stats.npz',mean=mean,std=std)
        np.save(mode+'.npy',(x-mean)/std)
        print(mode,x.shape,x.nbytes)
    import csv
    with open('coverage.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['episode','frames'])
        for i in ids[:48]:
            w.writerow([i,len(np.load(f'{i}.npz')['s'])])
