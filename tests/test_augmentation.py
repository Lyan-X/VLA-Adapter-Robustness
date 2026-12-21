"""CPU tests of parameter routing using a deterministic TensorFlow test double.

The historical TensorFlow integration test is in the implementation folder.
This double tests sharing and bounds, not TensorFlow's random algorithm.
"""
import hashlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/vla_robustness/integration"))
import goal03_augmentation as aug


def fold(seed, value):
    return hashlib.sha256(repr((seed,value)).encode()).digest()


def uniform(shape,seed,dtype=None):
    raw=hashlib.sha256(repr(seed).encode()).digest()
    return [int.from_bytes(raw[i*4:i*4+4],"big")/2**32 for i in range(shape[0])]


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.tf=types.SimpleNamespace(int32=int,float32=float,cast=lambda x,d:x,
           random=types.SimpleNamespace(experimental=types.SimpleNamespace(stateless_fold_in=fold),
                                        stateless_uniform=uniform))

    def test_routing_and_bounds(self):
        with patch.dict(sys.modules,{"tensorflow":self.tf}):
            for s in range(200):
                seed=(291,s)
                c1a=aug.photometric_parameters(seed,"C1",0,0)
                c1b=aug.photometric_parameters(seed,"C1",1,9)
                ga=aug.photometric_parameters(seed,"G",0,0)
                gb=aug.photometric_parameters(seed,"G",1,9)
                ia=aug.photometric_parameters(seed,"C2",0,0)
                ib=aug.photometric_parameters(seed,"C2",1,9)
                self.assertEqual(c1a,c1b)
                self.assertEqual(ga[0],c1a[0]);self.assertEqual(gb[0],c1a[0])
                self.assertEqual(ga[1:],ia[1:]);self.assertEqual(gb[1:],ib[1:])
                for p in (c1a,ga,gb,ia,ib):
                    for v,lo,hi in zip(p[1:],[.8,.8,.85,-.03],[1.2,1.2,1.15,.03]):
                        self.assertTrue(lo<=v<=hi)

    def test_invalid_mode(self):
        with patch.dict(sys.modules,{"tensorflow":self.tf}):
            with self.assertRaises(ValueError):aug.photometric_parameters((1,2),"bad")


if __name__=="__main__":unittest.main()
