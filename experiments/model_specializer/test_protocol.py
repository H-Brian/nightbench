import unittest
from protocol import make_rows,keyword_plan,SKILLS
from recount import success
class Check(unittest.TestCase):
 def test_template_partition(self):
  rows=make_rows()
  groups={s:{r['template'] for r in rows if r['split']==s} for s in ['train','dev','test']}
  self.assertEqual(set.intersection(*groups.values()),set());self.assertFalse(groups['train']&groups['test']);self.assertFalse(groups['dev']&groups['test'])
  self.assertEqual(len({r['text'] for r in rows}),128)
  for r in rows:self.assertEqual(sorted(r['options']),[0,1,2,3])
 def test_rule_abstains(self):
  self.assertEqual(keyword_plan('Move red left'),SKILLS.index(('red','left')))
  self.assertIsNone(keyword_plan('Do not move red left'))
  self.assertIsNone(keyword_plan('Move red to the side opposite left'))
  self.assertIsNone(keyword_plan('Move red and blue left'))
 def test_scoring_requested_not_selected(self):
  t=dict(valid=True,initial=[[0,-.12,.025],[0,.12,.025]],final=[[.22,-.12,.025],[0,.12,.025]])
  self.assertTrue(success(t,1,.22,.045));self.assertFalse(success(t,0,.22,.045));self.assertFalse(success(t,3,.22,.045))
  t['final'][1][0]=.09;self.assertFalse(success(t,1,.22,.045))
 def test_invalid(self):
  self.assertFalse(success(dict(valid=False,initial=[[0,-.12,.025],[0,.12,.025]],final=[[.22,-.12,.025],[0,.12,.025]]),1,.22,.045))
if __name__=='__main__':unittest.main()
