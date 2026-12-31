import unittest
from hybridrsi.k7 import candidates, score

class K7Tests(unittest.TestCase):
    def setUp(self):
        self.x = dict(case=0,input_digest='a',digest='b',n=20,rounds=3,
                      drafted=21,accepted_count=15,positions=[3]*5+[0,0],tpot_ms=3)

    def test_boundary(self):
        self.assertTrue(score([self.x],[self.x])['target'])
        self.assertFalse(score([dict(self.x,digest='c')],[self.x])['target'])

    def test_invalid(self):
        for fields in [dict(drafted=20),dict(positions=[3]*4+[0,3,0]),dict(accepted_count=14)]:
            with self.assertRaises(ValueError):
                score([dict(self.x,**fields)],[self.x])
        with self.assertRaises(ValueError):
            score([],[self.x])

    def test_order(self):
        self.assertEqual(candidates(24,7)[0],{})
        self.assertIn('HCCL_BUFFSIZE',candidates(24,7)[1])
        self.assertIn('DSPARK_HOIST_CONTEXT_KV',candidates(7,24)[1])
