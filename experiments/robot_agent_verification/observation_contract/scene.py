"""Small MuJoCo staged tabletop scene. Rendered 3D observations, no policy/arm actuation.
Fiducial grids are ordinary flat geoms generated from OpenCV's 4x4 dictionary."""
import numpy as np
import cv2
import mujoco
SIDE=.066
GOAL=np.array([.105,.025])
TARGET_MARKER=np.array([0.,-.092])
WORLD={1:np.array([-.20,-.16]),2:np.array([.23,.16])}
RADIUS=.035
PLANE=.008
RED_Z=.021
DICT=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
def marker(id,position):
    x,y=position; cell=SIDE/6
    data=cv2.aruco.generateImageMarker(DICT,id,6)
    parts=[f'<geom type="box" size="{SIDE/2+.009} {SIDE/2+.009} .002" pos="{x} {y} .005" rgba="1 1 1 1" contype="0" conaffinity="0"/>']
    for i,j in zip(*np.where(data==0)):
        a=x-SIDE/2+(j+.5)*cell;b=y+SIDE/2-(i+.5)*cell
        parts.append(f'<geom type="box" size="{cell/2+.00002} {cell/2+.00002} .0004" pos="{a} {b} .0076" rgba=".005 .005 .005 1" contype="0" conaffinity="0"/>')
    return ''.join(parts)
def body(name,pos,geoms):
    return f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">{geoms}</body>'
def xml():
    geom='<geom type="cylinder" size=".014 .009" rgba=".85 .025 .045 1"/>'
    cover='<geom type="box" size=".047 .047 .009" rgba=".22 .23 .24 1"/>'
    target_geom='<geom type="cylinder" size=".044 .003" pos="0 0 .004" rgba=".1 .6 .27 1"/>'
    return f"""<mujoco model="reference_fixture"><visual><global offwidth="640" offheight="480"/><headlight ambient=".22 .22 .22" diffuse=".45 .45 .45" specular="0 0 0"/><quality shadowsize="0"/></visual>
    <worldbody><light pos="0 0 1.2" dir="0 0 -1" diffuse=".7 .7 .7" castshadow="false"/>
    <geom type="plane" size=".8 .8 .1" rgba=".38 .4 .43 1"/>
    <camera name="cam" pos="0 0 .77" quat="1 0 0 0" fovy="43"/>
    {body('world_1',(*WORLD[1],0),marker(1,(0,0)))}{body('world_2',(*WORLD[2],0),marker(2,(0,0)))}
    {body('target',(GOAL[0],GOAL[1],0),target_geom)}{body('target_tag',(*(GOAL+TARGET_MARKER),0),marker(7,(0,0)))}{body('puck',(GOAL[0],GOAL[1],RED_Z),geom)}
    {body('distractor',(2,2,RED_Z),geom)}
    {body('cover_goal',(2,2,.03),cover)}{body('cover_1',(2,2,.03),cover)}{body('cover_2',(2,2,.03),cover)}
    </worldbody></mujoco>"""
def camera_quat(rx,ry,rz):
    # Intrinsic xyz-ish rotations around world axes; default camera looks down -Z.
    def q(axis,ang):
        v=np.zeros(4);v[0]=np.cos(ang/2);v[axis+1]=np.sin(ang/2);return v
    out=np.empty(4);tmp=np.empty(4)
    mujoco.mju_mulQuat(tmp,q(1,ry),q(0,rx));mujoco.mju_mulQuat(out,q(2,rz),tmp);return out
class Fixture:
    def __init__(self):
        self.m=mujoco.MjModel.from_xml_string(xml());self.d=mujoco.MjData(self.m)
        self.render=mujoco.Renderer(self.m,480,640)
        self.names={name:self.m.body(name).id for name in ['target','puck','distractor','cover_goal','cover_1','cover_2','target_tag','world_1','world_2']}
        self.cam=self.m.camera('cam').id
    def __enter__(self):return self
    def __exit__(self,*args):self.render.close()
    def render_case(self,target=GOAL,puck=GOAL,height=RED_Z,cam=(0,0,.77),rotation=(0,0,0),light=1.,cover=(),distractor=None,tag_offset=(0,0),world_offset=(0,0),world2_offset=(0,0)):
        m,d=self.m,self.d
        def setpos(name,xy,z):m.body_pos[self.names[name]]=[*xy,z]
        setpos('target',target,0);setpos('puck',puck,height)
        setpos('target_tag',np.array(target)+TARGET_MARKER+tag_offset,0)
        setpos('world_1',WORLD[1]+world_offset,0);setpos('world_2',WORLD[2]+world2_offset,0)
        setpos('distractor',(2,2) if distractor is None else distractor,RED_Z)
        for name,xy in [('cover_goal',np.array(target)+TARGET_MARKER),('cover_1',WORLD[1]),('cover_2',WORLD[2])]:
            setpos(name,xy if name in cover else (2,2),.03)
        m.cam_pos[self.cam]=cam;m.cam_quat[self.cam]=camera_quat(*rotation)
        m.light_diffuse[0]=np.array([.7,.7,.7])*light
        mujoco.mj_forward(m,d);self.render.update_scene(d,camera='cam')
        return self.render.render().copy()
def corners(center):
    x,y=center;h=SIDE/2
    return np.array([[x-h,y+h],[x+h,y+h],[x+h,y-h],[x-h,y-h]],np.float64)
