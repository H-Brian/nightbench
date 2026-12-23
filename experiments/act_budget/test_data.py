"""Optional integration tests for locally decoded arrays."""
import unittest
from pathlib import Path
import numpy as np
from data import ids,examples
from mask import plan

@unittest.skipUnless(Path(f'{ids[0]}.npz').exists(),'run prepare.py first')
class Alignment(unittest.TestCase):
    def test_windows(self):
        for i in (0,17,47,48,60,87):
            with np.load(f'{ids[i]}.npz') as d:
                a,s=d['a'],d['s']
            full=examples(i,'full')
            self.assertEqual(len(full),len(a)-9)
            for mode,off in [('quarter',0),('rotate',i%4)]:
                selected=examples(i,mode)
                ix=plan(len(a),10,4,off)['starts']
                np.testing.assert_array_equal(full[ix],selected)
                for j in [0,len(ix)-1]:
                    t=ix[j]
                    np.testing.assert_array_equal(selected[j,198:].reshape(10,6),a[t:t+10]-s[t])
