import unittest
import numpy as np
from scene import Fixture,GOAL,RED_Z
from verify import check_frame,target_transform,fiducials
from contract import verdict
P=dict(now=1.,capture_time=.95,seq=20,min_seq=20)
class Cases(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.fixture=Fixture();cls.initial=cls.fixture.render_case();cls.H,_=target_transform(fiducials(cls.initial))
 @classmethod
 def tearDownClass(cls):cls.fixture.render.close()
 def get(self,packet=P,**kw):return check_frame(self.fixture.render_case(**kw),self.H,packet)
 def test_clean(self):
  r=self.get();self.assertEqual(r['guarded_fixed'],'positive')
 def test_camera_shift(self):
  r=self.get(cam=(.065,-.035,.77));self.assertEqual(r['static'],'negative');self.assertEqual(r['guarded_fixed'],'positive')
 def test_target_moved_contracts(self):
  g=GOAL+[.055,0];r=self.get(target=g,puck=g)
  self.assertEqual(r['guarded_relative'],'positive');self.assertEqual(r['guarded_fixed'],'negative')
 def test_target_occlusion(self):
  r=self.get(cover=('cover_goal',));self.assertEqual(r['guarded_relative'],'unknown')
 def test_world_occlusion(self):
  r=self.get(cover=('cover_1',));self.assertEqual(r['guarded_fixed'],'unknown');self.assertEqual(r['guarded_relative'],'positive')
 def test_distractor(self):
  r=self.get(distractor=GOAL+[.07,.04]);self.assertEqual(r['guarded_fixed'],'unknown')
 def test_age_and_sequence(self):
  for p in [P|dict(capture_time=.5),P|dict(seq=10),P|dict(capture_time=1.01)]:
   self.assertEqual(self.get(packet=p)['guarded_fixed'],'unknown')
 def test_indistinguishable_retimestamp(self):
  # Same image and metadata, even if physical world differs. A function cannot know provenance from the pixels alone.
  a=check_frame(self.initial,self.H,P)
  self.fixture.render_case(puck=GOAL+[.07,0])
  b=check_frame(self.initial,self.H,P);self.assertEqual(a,b)
  self.assertEqual(b['guarded_fixed'],'positive')
 def test_common_reference_shift_counterexample(self):
  shift=np.array([.058,.012]);g=GOAL+shift
  r=self.get(target=g,puck=g,world_offset=shift,world2_offset=shift)
  self.assertGreater(np.linalg.norm(g-GOAL),.008)
  self.assertEqual(r['guarded_fixed'],'positive') # known limitation, never a safety certificate
 def test_height_scope(self):
  r=self.get(height=RED_Z+.075);self.assertEqual(r['guarded_fixed'],'positive')
  self.assertEqual(verdict(r['receipt'],'resting_height')['status'],'unknown')
class Contracts(unittest.TestCase):
 def test_no_receipt(self):self.assertEqual(verdict({})['status'],'unknown')
 def test_nonfinite(self):
  r=dict(metadata_fresh=True,target_reference='observed',world_reference='observed',object_status='visible_unique',target_displacement_m=0.,relative_object_m=[float('nan'),0.])
  self.assertEqual(verdict(r)['status'],'unknown')
 def test_margin(self):
  r=dict(metadata_fresh=True,target_reference='observed',world_reference='observed',object_status='visible_unique',target_displacement_m=0.,relative_object_m=[.034,0.])
  self.assertEqual(verdict(r)['status'],'positive');self.assertEqual(verdict(r,margin_m=.005)['status'],'unknown')
if __name__=='__main__':unittest.main()
