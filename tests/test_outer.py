import unittest
from hybridrsi.outer import LAYERS, Search, Plan
class TestOuter(unittest.TestCase):
    def profile(self,hot=2,gap=.01):
        return dict(layer_us={str(i):1000 if i==hot else 1 for i in LAYERS},host_fraction=gap,indexed_fraction=.5)
    def test_hot(self):
        for hot in LAYERS:
            s=Search()
            p=s.propose(self.profile(hot))
            self.assertEqual(p[2].variants.index(3),LAYERS.index(hot))
    def test_host(self):
        self.assertEqual(Search().propose(self.profile(gap=.95))[1],"pipeline")
    def test_rollback(self):
        s=Search()
        p=s.propose(self.profile())
        s.decide(p,False,-.1)
        self.assertEqual(s.best,Plan())
        q=s.propose(self.profile())
        self.assertNotEqual(p[2],q[2])
        s.decide(q,True,.02)
        self.assertEqual(s.best,q[2])
    def test_bad_trace(self):
        with self.assertRaises(ValueError):Search().propose(self.profile(gap=float("nan")))
