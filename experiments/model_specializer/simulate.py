"""Paired actual MuJoCo physics trials; simple mocap pusher (NOT a robot arm).
Four choices in each scene run under the same controller and initial coordinates.
Models choose skills, never low-level movement. Independent labeled goal for scoring only.
"""
import json,hashlib,math
from pathlib import Path
import numpy as np
import mujoco
from protocol import SKILLS

TARGET=.22
TOL=.045
XML="""<mujoco model="two_cube_sorting">
 <compiler angle="radian"/><option timestep=".002" gravity="0 0 -9.81" integrator="implicitfast"/>
 <worldbody><geom type="plane" size="1 1 .1" friction=".6 .01 .001"/>
 <body name="red" pos="{rx} -.12 .026"><freejoint/><geom type="box" size=".025 .025 .025" mass=".08" rgba="1 0 0 1" friction="{friction} .01 .001"/></body>
 <body name="blue" pos="{bx} .12 .026"><freejoint/><geom type="box" size=".025 .025 .025" mass=".08" rgba="0 0 1 1" friction="{friction} .01 .001"/></body>
 <body name="pusher" mocap="true" pos="0 0 .25"><geom type="sphere" size=".022" rgba=".2 .2 .2 1" friction=".25 .01 .001"/></body>
 {obstacle}
 </worldbody></mujoco>"""
def make_scene(rid, goal, blocked=False):
 seed=int(hashlib.sha256(rid.encode()).hexdigest()[:8],16)
 rng=np.random.default_rng(seed)
 return dict(rx=float(rng.uniform(-.035,.035)),bx=float(rng.uniform(-.035,.035)),friction=float(rng.uniform(.25,.8)),
    obstacle=(goal if blocked else None))
def run(scene,skill):
 obs=scene['obstacle']; wall=''
 if obs is not None:
  c,d=SKILLS[obs];y=-.12 if c=='red' else .12;s=-1 if d=='left' else 1
  wall=f'<geom name="barrier" type="box" pos="{s*.115} {y} .06" size=".012 .10 .06" rgba=".5 .5 .5 1"/>'
 m=mujoco.MjModel.from_xml_string(XML.format(**{k:v for k,v in scene.items() if k!='obstacle'},obstacle=wall))
 data=mujoco.MjData(m);bid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,c) for c in ['red','blue']]
 def measure():return data.xpos[bid].copy()
 def advance(n):
  for _ in range(n):mujoco.mj_step(m,data)
 def move(x,y,z):data.mocap_pos[0]=[x,y,z]
 advance(120); initial=measure()
 c,d=SKILLS[skill];idx=0 if c=='red' else 1;sgn=-1 if d=='left' else 1
 x,y=initial[idx,:2];p=x-sgn*.065
 move(p,y,.025);advance(10)
 # Fixed incremental motion with feedback; same time budget for every method.
 for i in range(850):
  if sgn*measure()[idx,0]>=TARGET-.01:break
  p+=sgn*.00055
  # Guard max travel and stop if a blocked skill won't advance. Not learned.
  if abs(p)>TARGET+.04:break
  move(p,y,.025);advance(1)
 move(p,y,.25);advance(250);final=measure()
 return dict(skill=skill,initial=initial.tolist(),final=final.tolist(),controller_returned=True,
  simulated_seconds=float(data.time),valid=bool(np.isfinite(final).all()))
def completed(trial,goal):
 if not trial['valid']:return False
 c,d=SKILLS[goal];i=0 if c=='red' else 1;s=-1 if d=='left' else 1
 v=np.array(trial['final']);q=np.array(trial['initial'])
 return bool(abs(v[i,0]-s*TARGET)<=TOL and abs(v[i,1]-q[i,1])<=.035 and abs(v[i,2]-.025)<=.035 and np.linalg.norm(v[1-i]-q[1-i])<=.025)
if __name__=='__main__':
 rows=[r for r in json.loads(Path('protocol.json').read_text()) if r['split']=='test']
 trials=[]
 for n,r in enumerate(rows):
  for blocked in [False,True] if '-0-' in r['id'] else [False]:
   scene=make_scene(r['id'],r['goal'],blocked)
   options=[]
   for skill in range(4):
    t=run(scene,skill);t['requested_success']=completed(t,r['goal']);t['selected_success']=completed(t,skill);options.append(t)
   trials.append(dict(id=r['id'],family=r['family'],goal=r['goal'],blocked=blocked,scene=scene,options=options))
 Path('simulation-results.json').write_text(json.dumps(dict(mujoco=mujoco.__version__,target_m=TARGET,tolerance_m=TOL,scenes=trials),indent=2)+'\n')
 for blocked in (False,True):
  ss=[t for t in trials if t['blocked']==blocked]
  print('blocked',blocked,'scenes',len(ss),'physics trials',4*len(ss),'correct choice success',sum(t['options'][t['goal']]['requested_success'] for t in ss), 'wrong choice successes',sum(o['requested_success'] for t in ss for o in t['options'] if o['skill']!=t['goal']),flush=True)
