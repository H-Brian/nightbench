from pathlib import Path
import sys, csv, math
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'evidence/engines'))
import experiment as env
import numpy as np

teacher = env.action

def observe(px,py,cx,cy,gx,gy):
    # Overhead RGB position markers. Separate channels preserve overlapping centers.
    pixels=np.rint(np.array([[px,py],[cx,cy],[gx,gy]])*200).astype(int)+64
    assert pixels.min()>=0 and pixels.max()<128
    frame=np.zeros((128,128,3),dtype=np.uint8)
    frame[pixels[:,1],pixels[:,0],range(3)]=255
    y,x,ch=np.nonzero(frame)
    ids=np.argsort(ch)
    p,c,g=(np.stack([x[ids],y[ids]],axis=1)-64)*.005
    u,h=g-c
    d=math.hypot(u,h)
    if d==0:
        return [0.,0.,0.],(0.,0.)
    u,h=u/d,h/d
    dx,dy=c-p
    return [d,u*dx+h*dy,h*dx-u*dy],(u,h)

def control(mode,policy,px,py,cx,cy,gx,gy,examples=None):
    x,(u,h)=observe(px,py,cx,cy,gx,gy)
    if mode=='reference':
        a,b=teacher(mode,None,px,py,cx,cy,gx,gy)
        examples.append([*x,u*a+h*b,u*b-h*a])
        return a,b
    w,v=policy
    z=np.array([(x[0]-.1)/.13,(x[1]-.06)/.05,x[2]/.04,1])
    a,b=z@v[:4]+np.tanh(z@w)@v[4:]
    s=max(1.,math.hypot(a,b)/.17)
    return (u*a-h*b)/s,(h*a+u*b)/s

def select(data,seed):
    yield 'full',40,data.reshape(-1,5)
    # Smoothed marginal occupancy against earlier history, in goal coordinates.
    grid=np.arange(-.3,.301,.005)
    p=np.exp(-.5*((data[:,:,:3,None]-grid)/.005)**2)
    p/=3*p.sum(axis=-1,keepdims=True)
    hist=p.cumsum(axis=1)[:,:-1]/np.arange(1,40)[None,:,None,None]
    change=((np.sqrt(p[:,1:])-np.sqrt(hist))**2).sum(axis=(2,3))
    ranks=np.argsort(-change[:,:-1],axis=1,kind='stable')+1
    order=np.argsort(np.random.default_rng(seed+900).random(data.shape[:2]),axis=1)
    for k in (20,10,4,2):
        yield 'uniform',k,data[:,np.rint(np.linspace(0,39,k)).astype(int)].reshape(-1,5)
        yield 'random',k,data[np.arange(len(data))[:,None],np.sort(order[:,:k])].reshape(-1,5)
        if k>2:
            idx=np.sort(np.pad(ranks[:,:k-2],((0,0),(1,1)),constant_values=(0,39)))
            yield 'novelty',k,data[np.arange(len(data))[:,None],idx].reshape(-1,5)

def run(seed):
    env.action=control
    sim=env.MuJoCo(240)
    demos=[]
    for start in env.layouts(seed,128):
        obs=[]
        env.rollout(start,'reference',None,240,sim,obs)
        demos.append(obs)
    w=np.random.default_rng(seed+100).standard_normal((4,96))*1.4
    rows=[]
    for name,k,xy in select(np.array(demos),seed):
        assert xy.shape==(128*k,5)
        phi=env.basis(xy[:,:3],w)
        v=np.linalg.solve(phi.T@phi+len(xy)*1e-5*np.eye(100),phi.T@xy[:,3:])
        for start in env.layouts(81223,128):
            r=env.rollout(start,name,(w,v),240,sim)
            rows.append([seed,name,k,start['layout'],r['distance']*1000])
        print(seed,name,k,flush=True)
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool, open('trials.csv','w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('seed method frames layout mm'.split())
        for rows in pool.map(run,[71,72,73]):
            out.writerows(rows)
