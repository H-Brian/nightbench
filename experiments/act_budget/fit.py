import time,resource,sys,json,os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from core import model
from data import examples,ids
torch.set_num_threads(1)
seed=int(sys.argv[1])
mode=sys.argv[2]
torch.manual_seed(seed)
x=torch.from_numpy(np.load(('full' if mode in ('state','early') else mode)+'.npy'))
if mode=='state': x[:,6:198]=0
m=model()
opt=torch.optim.AdamW(m.parameters(),lr=.002)
def predict(batch):
    return m({'s':batch[:,:6],'rgb':batch[:,6:198]})[0].flatten(1)
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
steps=0
timer=0
checkpoints=[]
fullsteps=4*((len(np.load('full.npy',mmap_mode='r'))+127)//128)
end=fullsteps if mode=='quarter' else 4*((len(x)+127)//128)
if mode=='early': end=fullsteps//4
while steps<end:
    t=time.perf_counter()
    for idx in torch.randperm(len(x)).split(128):
        batch=x[idx]
        opt.zero_grad(set_to_none=True)
        loss=(predict(batch)-batch[:,198:]).abs().mean()
        loss.backward()
        opt.step()
        steps+=1
        if steps in (4*((len(x)+127)//128),end):
            timer+=time.perf_counter()-t
            rec=dict(mode=mode if not checkpoints else 'equal',seed=seed,n=len(x),steps=steps,seconds=timer,peak_mib=rss())
            print(rec,flush=True)
            checkpoints.append((rec,{k:v.detach().clone() for k,v in m.state_dict().items()}))
            t=time.perf_counter()
        if steps==end:break
    timer+=time.perf_counter()-t
stats=np.load('stats.npz')
m.eval()
for r,weights in checkpoints:
    m.load_state_dict(weights)
    r['scores']=[]
    with torch.no_grad():
        for i in range(48,88):
            z=(examples(i,'full')-stats['mean'])/stats['std']
            if mode=='state':z[:,6:198]=0
            err=np.abs(predict(torch.from_numpy(z)).numpy()-z[:,198:])
            assert np.isfinite(err).all()
            r['scores'].append([int(ids[i]),float(err.mean()),float((err*stats['std'][198:])[:,5::6].mean()),float(err[:,:6].mean())])
    json.dump(r,open(f"{r['mode']}-{seed}.json",'w'))
