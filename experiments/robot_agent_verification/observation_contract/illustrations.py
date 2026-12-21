"""Generate a local montage of the originally staged scene examples (not external media)."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from scene import Fixture,GOAL
from study import config
from verify import fiducials,target_transform,check_frame
cases=[('clean',True),('camera_translation',True),('target_shift',False),('target_shift',True),
       ('target_marker_occluded',True),('common_reference_shift',True),('raised_object',True),('target_tag_slip',False)]
canvas=Image.new('RGB',(1280,600),'white');d=ImageDraw.Draw(canvas)
packet=dict(now=1.,capture_time=.95,seq=20,min_seq=20)
with Fixture() as f:
 H,_=target_transform(fiducials(f.render_case()))
 for j,(c,inside) in enumerate(cases):
  state=config(c,20,inside);im=f.render_case(**state)
  r=check_frame(im,H,packet)
  x=j%4*320;y=j//4*300
  canvas.paste(Image.fromarray(im).resize((320,240)),(x,y+24))
  d.text((x+4,y+4),c,fill='black')
  d.text((x+4,y+266),f"Static: {r['static']} | fixed: {r['guarded_fixed']}",fill='black')
  d.text((x+4,y+282),f"Relative: {r['guarded_relative']}",fill='black')
canvas.save('staged_examples.jpg',quality=90)
