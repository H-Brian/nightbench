"""Predeclared scenario grid in staged MuJoCo 3-D images. No robot policy, motion, or claims of real hardware behavior.
Each strategy sees the identical image and metadata. Every scenario has paired inside/outside placements."""
import sys,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import cv2,mujoco
from OpenGL import GL
from scene import Fixture,GOAL,RED_Z,RADIUS
from verify import *
SEEDS=list(range(20,30))
CONDITIONS=['clean','camera_translation','camera_tilt','lighting_dim','target_shift','camera_and_target_shift',
            'target_marker_occluded','one_world_marker_occluded','both_world_markers_occluded','red_distractor',
            'honestly_stale','restamped_stale','raised_object','near_boundary','target_tag_slip','one_world_tag_slip',
            'common_reference_shift']
METHODS=['static','target_relative','fixed_world','guarded_fixed','guarded_relative']
def summarize(rows,truth,methods=METHODS):
    out={}
    for method in methods:
        c=Counter((str(r[truth]),r[method]) for r in rows)
        out[method]={f'{y}_{v}':c[(str(y),v)] for y in [True,False] for v in ['positive','negative','unknown']}
    return out
def config(condition,seed,inside):
    rng=np.random.default_rng(seed)
    ang=rng.uniform(0,2*np.pi); direction=np.array([np.cos(ang),np.sin(ang)])
    offset=direction*(rng.uniform(.005,.020) if inside else rng.uniform(.055,.073))
    sign=1 if seed%2==0 else -1
    shift=np.array([.058,sign*.012])
    state=dict(target=GOAL.copy(),puck=GOAL+offset)
    if condition in ['camera_translation','camera_and_target_shift']:
        state['cam']=(sign*.065,-.035,.77)
    if condition=='camera_tilt':
        state.update(rotation=(sign*.10,-.09,sign*.12),cam=(0,0,.77))
    if condition=='lighting_dim':state['light']=.22
    if condition in ['target_shift','camera_and_target_shift','common_reference_shift']:
        state['target']=GOAL+shift; state['puck']=state['target']+offset if inside else GOAL+direction*.004
    if condition=='target_marker_occluded':state['cover']=('cover_goal',)
    if condition=='one_world_marker_occluded':state['cover']=('cover_1',)
    if condition=='both_world_markers_occluded':state['cover']=('cover_1','cover_2')
    if condition=='red_distractor':
        state['distractor']=GOAL if not inside else GOAL+np.array([-.065,.06])
    if condition=='raised_object':
        state['height']=RED_Z+.075
    if condition=='near_boundary':
        state['puck']=GOAL+direction*(RADIUS+(-.0015 if inside else .0015))
    if condition=='target_tag_slip':
        state['tag_offset']=(.058,0)
        # object can be at the tag-inferred target rather than the real target
        if not inside:state['puck']=GOAL+np.array([.058,0])+direction*.004
    if condition=='one_world_tag_slip':state['world_offset']=(.025,0)
    if condition=='common_reference_shift':
        state['world_offset']=tuple(shift);state['world2_offset']=tuple(shift)
    return state
def run():
    rows=[]
    with Fixture() as fixture:
        renderer=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'llvmpipe' in renderer.lower() or 'softpipe' in renderer.lower(),renderer
        initial=fixture.render_case()
        cal,err=target_transform(fiducials(initial));assert cal is not None
        # exercise both an old inside frame and old outside frame with truthful vs retimestamped metadata.
        for condition in CONDITIONS:
            for seed in SEEDS:
                for intended_inside in [True,False]:
                    state=config(condition,seed,intended_inside)
                    img=fixture.render_case(**state)
                    # Ground truth taken from actual simulated body world positions, not image or checker.
                    xy=fixture.d.xpos[fixture.names['puck']].copy()
                    goal=fixture.d.xpos[fixture.names['target']].copy()
                    target_tag=fixture.d.xpos[fixture.names['target_tag']].copy()
                    assert np.allclose(xy[:2],state['puck']) and np.allclose(goal[:2],state['target'])
                    planar=bool(np.linalg.norm(xy[:2]-goal[:2])<=RADIUS)
                    fixed=bool(planar and np.linalg.norm(goal[:2]-GOAL)<=MAX_TARGET_MOVE)
                    physical_proxy=bool(fixed and abs(xy[2]-RED_Z)<.003)
                    packet=dict(now=1.,capture_time=.95,seq=20,min_seq=20)
                    if condition in ['honestly_stale','restamped_stale']:
                        other=config('clean',seed,not intended_inside)
                        img=fixture.render_case(**other)
                        if condition=='honestly_stale':packet.update(capture_time=.45,seq=10)
                    # Same original packet goes through each strategy.
                    evidence=check_frame(img,cal,packet)
                    rows.append(dict(condition=condition,seed=seed,intended_inside=intended_inside,
                       relative_planar=planar,fixed_planar=fixed,fixed_resting_height_proxy=physical_proxy,
                       actual_puck_xyz_m=xy.tolist(),actual_goal_xyz_m=goal.tolist(),actual_target_tag_xyz_m=target_tag.tolist(),
                       hypothetical_packet=packet,**evidence))
            print(condition,len(rows),flush=True)
    return rows,renderer
if __name__=='__main__':
    rows,renderer=run()
    # Method claims differ: target-relative method must not be penalized for target moving on relative-task contract.
    summary={truth:summarize(rows,truth) for truth in ['fixed_planar','relative_planar','fixed_resting_height_proxy']}
    by={c:{t:summarize([x for x in rows if x['condition']==c],t) for t in ['fixed_planar','relative_planar','fixed_resting_height_proxy']} for c in CONDITIONS}
    Path('results.json').write_text(json.dumps(dict(summary=summary,by_condition=by,rows=rows,versions=dict(mujoco=mujoco.__version__,opencv=cv2.__version__,numpy=np.__version__,renderer=renderer)),indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
