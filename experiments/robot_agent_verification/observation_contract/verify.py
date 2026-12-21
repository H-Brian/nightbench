"""Offline evidence checks: deterministic 2-D geometry, not certified task or motion safety."""
import cv2
import numpy as np
from scene import DICT,WORLD,TARGET_MARKER,GOAL,RADIUS,corners
DETECT=cv2.aruco.ArucoDetector(DICT,cv2.aruco.DetectorParameters())
# illustrative requirements, not validated real-world tolerances
MAX_AGE=.20
MAX_TARGET_MOVE=.008
def fiducials(rgb):
    cs,ids,_=DETECT.detectMarkers(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    if ids is None:return {}
    result={}
    for ci,i in zip(cs,ids.ravel()):
        i=int(i)
        if i in result:return {}  # ambiguous duplicated identity
        result[i]=ci.reshape(4,2).astype(np.float64)
    return result
def fit(points,pixels):
    # World plane -> pixel homography; calculate residual in pixels.
    if len(points)<4:return None,None
    H,_=cv2.findHomography(np.asarray(points,np.float64),np.asarray(pixels,np.float64),0)
    if H is None or not np.isfinite(H).all():return None,None
    proj=cv2.perspectiveTransform(np.asarray(points,np.float64)[None],H)[0]
    error=float(np.max(np.linalg.norm(proj-pixels,axis=1)))
    if error>2.0:return None,error
    return H,error
def map_point(H,xy):
    if H is None:return None
    try:
        p=cv2.perspectiveTransform(np.asarray(xy,np.float64).reshape(1,1,2),np.linalg.inv(H))[0,0]
        return p if np.isfinite(p).all() else None
    except (np.linalg.LinAlgError,cv2.error):return None
def object_center(rgb):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    mask=((r>80)&(r-g>40)&(r-b>35)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    valid=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=35]
    if len(valid)!=1:return None,'object_missing' if not valid else 'object_ambiguous'
    i=valid[0];x,y,w,h,n=stats[i]
    if x<=1 or y<=1 or x+w>=rgb.shape[1]-1 or y+h>=rgb.shape[0]-1:return None,'clipped_object'
    return centers[i].astype(float),None
def target_transform(markers):
    if 7 not in markers:return None,None
    return fit(corners(TARGET_MARKER),markers[7])
def world_transform(markers):
    present=[i for i in WORLD if i in markers]
    # Require both tags, fixed relative calibration, not one four-point self-fit.
    if len(present)!=2:return None,None
    return fit(np.concatenate([corners(WORLD[i]) for i in present]),np.concatenate([markers[i] for i in present]))
def check_frame(rgb,initial_H,packet):
    marks=fiducials(rgb);center,why=object_center(rgb)
    Ht,terr=target_transform(marks);Hw,werr=world_transform(marks)
    # Geometric evidence relative only to the target's current marker.
    frozen=map_point(initial_H,center) if center is not None else None
    relative=map_point(Ht,center) if center is not None else None
    target_pixel=cv2.perspectiveTransform(np.array([[[0.,0.]]]),Ht)[0,0] if Ht is not None else None
    target_world=map_point(Hw,target_pixel) if target_pixel is not None else None
    age=packet['now']-packet['capture_time']
    fresh=(0<=age<=MAX_AGE and packet['seq']>=packet['min_seq'])
    def verdict(p):return 'unknown' if p is None else 'positive' if np.linalg.norm(p)<=RADIUS else 'negative'
    static=verdict(frozen);moving=verdict(relative)
    drift=float(np.linalg.norm(target_world-GOAL)) if target_world is not None else None
    fixed='unknown' if target_world is None or moving=='unknown' else 'negative' if drift>MAX_TARGET_MOVE else moving
    # Invalid timing overrides geometry. 'Fresh' assumes trustworthy producer metadata.
    guarded_fixed=fixed if fresh else 'unknown'; guarded_relative=moving if fresh else 'unknown'
    return dict(static=static,target_relative=moving,fixed_world=fixed,guarded_fixed=guarded_fixed,guarded_relative=guarded_relative,
      receipt=dict(marker_ids=sorted(marks.keys()),object_status=why or 'visible_unique',age_s=age,sequence=packet['seq'],
        min_sequence=packet['min_seq'],metadata_fresh=fresh,target_reference='observed' if Ht is not None else 'unknown',
        world_reference='observed' if Hw is not None else 'unknown',world_fit_max_px=werr,target_fit_max_px=terr,
        target_world_m=target_world.tolist() if target_world is not None else None,
        target_displacement_m=drift,relative_object_m=relative.tolist() if relative is not None else None,
        frozen_object_m=frozen.tolist() if frozen is not None else None))
