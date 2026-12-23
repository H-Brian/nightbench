"""Matched free releases. SI units, xyzw for Bullet, wxyz for MuJoCo."""
import csv
import numpy as np
import mujoco as m
import pybullet as b

walls = [((0,0,-.01),(.3,.3,.01))]
for sign in (-1,1):
    walls.extend([((sign*.054,0,.025),(.004,.058,.025)),
                  ((0,sign*.054,.025),(.05,.004,.025))])
half = .0125
size = [half]*3

def vec(v):
    return ' '.join(map(str,v))

def starts():
    rng = np.random.default_rng(2212)
    for i in range(128):
        x,y = (0,0) if i<16 else ((.15,0) if i<32 else rng.uniform(0,.055,2))
        angle = rng.uniform(0,np.pi/4)
        q = [0,0,np.sin(angle/2),np.cos(angle/2)]
        v = list(rng.uniform(-.12,.12,2)) if i>=32 else [0,0]
        yield [x,y,rng.uniform(.08,.14)],q,v+[0]

def setup(hz):
    b.resetSimulation()
    b.setGravity(0,0,-9.81)
    b.setTimeStep(1/hz)
    def box(p,s,mass):
        shape = b.createCollisionShape(b.GEOM_BOX,halfExtents=s)
        obj = b.createMultiBody(mass,shape,basePosition=p)
        b.changeDynamics(obj,-1,lateralFriction=.75,linearDamping=0,angularDamping=0)
        return obj
    xml = ''
    for p,s in walls:
        box(p,s,0)
        xml += f'<geom type="box" pos="{vec(p)}" size="{vec(s)}"/>'
    body = box([0,0,.1],size,.03)
    model = m.MjModel.from_xml_string(f'''<mujoco><option timestep="{1/hz}"/>
    <default><geom friction="0.5625 0.005 0.0001" solref="0.005 1"/></default>
    <worldbody>{xml}<body><freejoint/><geom type="box" size="{vec(size)}"
    mass="0.03"/></body></worldbody></mujoco>''')
    return body,model

def summarize(trace):
    x,y,z,dx,dy,dz,speed,spin = np.array(trace).T
    low = z-dz
    a = (np.hypot(x,y)<.0375)&(z<.05)&(z>-.008)
    c = (np.maximum(abs(x),abs(y))<.05)&(low<=.005)&(speed<=.02)
    floor = abs(low)<=.001
    stable = floor & (abs(x)+dx<=.05)&(abs(y)+dy<=.05)&(speed<.02)&(spin<.5)
    def first(mask):
        return int(np.argmax(mask)+1) if mask.any() else 0
    result = dict(x=x[-1],y=y[-1],z=z[-1],bottom=low[-1],speed=speed[-1],
                  floor=first(floor),ref=int(stable[-13:].all()))
    # Exploratory decomposition added after the first run.
    margin = .05-np.maximum(abs(x)+dx,abs(y)+dy)
    result.update(clearance=min(margin[-13:]), gap=max(abs(low[-13:])),
                  peak_v=max(speed[-13:]),peak_w=max(spin[-13:]))
    for key,mask in [('A',a),('B',c)]:
        held = np.convolve(mask.astype(int),np.ones(6),'valid')==6
        result[key+'end'] = int(mask[-1])
        result[key+'first'] = first(mask)
        result[key+'six'] = first(held)+5 if held.any() else 0
    return result

def trial(hz,i,start):
    # Recreate the world for each pair to clear contact caches.
    body,model = setup(hz)
    d = m.MjData(model)
    p,q,v = start
    b.resetBasePositionAndOrientation(body,p,q)
    b.resetBaseVelocity(body,v,[0]*3)
    d.qpos[:] = p+q[-1:]+q[:3]
    d.qvel[:3] = v
    traces = {'MJ':[], 'PB':[]}
    for _ in range(60):
        m.mj_step(model,d,nstep=hz//60)
        for _ in range(hz//60):
            b.stepSimulation()
        pos,quat = b.getBasePositionAndOrientation(body)
        lin,ang = b.getBaseVelocity(body)
        rot = np.empty(9)
        m.mju_quat2Mat(rot,d.qpos[3:])
        for label,xyz,r,u,w in [('MJ',d.qpos[:3],rot,d.qvel[:3],d.qvel[3:]),
                                 ('PB',pos,b.getMatrixFromQuaternion(quat),lin,ang)]:
            extent = half*np.abs(np.reshape(r,(3,3))).sum(axis=1)
            traces[label].append([*xyz,*extent,np.linalg.norm(u),np.linalg.norm(w)])
    for name,trace in traces.items():
        assert np.isfinite(trace).all()
        yield dict(hz=hz,scene=i,engine=name,**summarize(trace))

if __name__=='__main__':
    b.connect(b.DIRECT)
    rows = [row for hz in (480,960) for i,s in enumerate(starts()) for row in trial(hz,i,s)]
    b.disconnect()
    with open('results.csv','w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
