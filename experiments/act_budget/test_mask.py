import unittest
from mask import plan
class TestPlan(unittest.TestCase):
    def test_coverage_and_boundaries(self):
        for n in range(1,40):
            for h in [1,3,10,40]:
                for stride in [1,2,4,12]:
                    for offset in range(stride):
                        r=plan(n,h,stride,offset)
                        covered={t for i in r['starts'] for t in range(i,i+h)}
                        self.assertTrue(all(0<=t<n for t in covered))
                        self.assertEqual(len(covered),r['commands_covered'])
                        self.assertEqual(r['selected'],len(r['starts']))
    def test_invalid(self):
        for args in [(0,), (8,0),(3,4,0),(4,1,3,3),(4,1,3,-1)]:
            with self.assertRaises(ValueError):
                plan(*args)
