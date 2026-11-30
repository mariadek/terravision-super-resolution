import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pansharpening as gsa
from prisma_validation_metrics import degrade
from validate_prisma import largest_valid_rectangle
from prisma_processing import correct_cross_track_illumination

class NumericalTests(unittest.TestCase):
    def test_dependent_bands(self):
        x=np.arange(36,dtype=float).reshape(6,6)
        hs=np.stack([x,x,2*x,np.ones_like(x)],axis=-1)
        i=x-x.mean()
        orth,means,coeff=gsa.orthogonalize_hyperspectral(hs,i)
        np.testing.assert_allclose(gsa.invert_orthogonalization(orth,means,coeff,i.ravel()),hs,atol=1e-10)
    def test_constant_pan(self):
        with self.assertRaises(ValueError): gsa.adjust_pan(np.ones((6,6)),np.arange(4))
    def test_degrade(self):
        np.testing.assert_allclose(degrade(np.ones((2,12,18))),1)
        a=np.ones((2,12,18));a[:,0,0]=np.nan
        self.assertTrue(np.isnan(degrade(a)[0,0,0]))
    def test_rectangle(self):
        self.assertEqual(largest_valid_rectangle(np.array([[0,1,1],[0,1,1]],bool)),(1,0,2,2))
    def test_illumination(self):
        a=np.ones((40,10,2),dtype=np.float32)
        b,g=correct_cross_track_illumination(a,['VNIR','SWIR'])
        np.testing.assert_allclose(b,a);np.testing.assert_allclose(g,1)
if __name__=='__main__': unittest.main()
