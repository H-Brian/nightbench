import unittest
import train as t
from stagger import phase
import numpy as np

class BudgetTests(unittest.TestCase):
    def test_markers(self):
        obs,axis=t.observe(-.08,.01,0,0,.2,0)
        np.testing.assert_allclose(obs,[.2,.08,.01])
        np.testing.assert_allclose(axis,[1,0])
        self.assertEqual(t.observe(0,0,0,0,0,0)[0],[0,0,0])

    def test_alignment(self):
        d=np.zeros((128,40,5))
        d[:,:,0]=np.arange(40)*.005
        d[:,:,3]=np.arange(128)[:,None]
        d[:,:,4]=np.arange(40)
        for fn in (t.select,phase):
            for name,k,a in fn(d,71):
                np.testing.assert_array_equal(a[:,3],np.repeat(np.arange(128),k))
                np.testing.assert_allclose(a[:,0],a[:,4]*.005)
                times=a[:,4].reshape(128,k)
                self.assertTrue((np.diff(times,axis=1)>0).all())
                if name in ('uniform','novelty'):
                    self.assertTrue((times[:,0]==0).all() and (times[:,-1]==39).all())
                if name=='phase':
                    self.assertEqual(len(np.unique(times)),40)
