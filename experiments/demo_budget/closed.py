"""Run from experiments/demo_budget. Output one row per paired rollout."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from train import env, np, teacher

def record(mode,policy,px,py,cx,cy,gx,gy,examples=None):
    vx,vy=teacher(mode,policy,px,py,cx,cy,gx,gy,examples)
    dx,dy=gx-cx,gy-cy
    d=np.hypot(dx,dy)
    u,h=(dx/d,dy/d) if d>=.001 else (1.,0.)
    examples[-1][:3]=[d,u*(cx-px)+h*(cy-py),-h*(px-cx)+u*(py-cy)]
    examples[-1].extend([px,py,vx,vy,u,h])
    return vx,vy

def estimate(pos,observed,mm):
    q=np.rint(pos*1000/mm)*mm/1000
    velocity=20*np.diff(q,axis=1)
    t=np.arange(5,34)
    shifts=np.array([0,-1,1,-2,2,-3,3,-4,4,-5,5])
    error=[np.mean((velocity[:,t]-observed[:,t+s])**2,axis=(1,2)) for s in shifts]
    return shifts[np.argmin(error,axis=0)]

def run(seed):
    sim=env.MuJoCo(240)
    env.action=record
    demos=[]
    for start in env.layouts(seed,128):
        obs=[]
        env.rollout(start,'reference',None,240,sim,obs)
        demos.append(obs)
    env.action=teacher
    data=np.array(demos)
    t=np.arange(5,35)
    x=data[:,t,:3].reshape(-1,3)
    u,h=data[:,t,9],data[:,t,10]
    w=np.random.default_rng(seed+100).standard_normal((4,96))*1.4
    phi=env.basis(x,w)
    fit=np.linalg.solve(phi.T@phi+len(x)*1e-5*np.eye(100),phi.T)
    cache={}
    rows=[]
    for d in [0,-5,-2,2,5]:
        obs=data[:,np.clip(np.arange(40)-d,0,39),7:9]
        assert np.array_equal(obs[:,t+d],data[:,t,7:9])
        for mm in [0,1,5]:
            correction=estimate(data[:,:,5:7],obs,mm) if mm else np.zeros(128,int)
            idx=t[None,:]+correction[:,None]
            a,b=obs[np.arange(128)[:,None],idx].transpose(2,0,1)
            y=np.stack([u*a+h*b,u*b-h*a],axis=2).reshape(-1,2)
            if d==0 and mm==0:
                np.testing.assert_allclose(y,data[:,t,3:5].reshape(-1,2),atol=1e-12)
            key=y.tobytes()
            if key not in cache:
                policy=(w,fit@y)
                cache[key]=[env.rollout(start,'policy',policy,240,sim)['distance']*1000
                            for start in env.layouts(seed+9000,128)]
            for i,dist in enumerate(cache[key]):
                rows.append([seed,d,mm,int(sum(correction==d)),i,round(dist,7),int(dist<=20)])
    return rows

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('seed delay_frames feedback_mm exact_of_128 layout final_mm success'.split())
    with ProcessPoolExecutor(3) as pool:
        for rows in pool.map(run,[814,815,816] if '--replicate' in sys.argv else [811,812,813]):
            out.writerows(rows)
