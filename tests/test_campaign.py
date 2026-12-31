import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from hybridrsi.experiment import optimize

def sample(t):
    return dict(model="tiny",device="cpu",accuracy=1,passed=True,results=[
        dict(case="repeat",length=128,batch_size=2,tokens=32,tpot_ms=t,p95_ms=1,
             prefix_hit_rate=.96,accuracy=1,passed=True,output_digest="ok")])

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)/"plan.json"
        self.plan=dict(scenario={"device":"cpu"},pairs=4,cycles=2,aa_pairs=4,
                       baseline={"name":"a","cmd":["a"]},candidates=[{"name":"b","cmd":["b"]}])

    def test_reverse_and_duplicate(self):
        self.p.write_text(json.dumps(self.plan))
        with patch("hybridrsi.experiment._run",side_effect=lambda t,*_:sample(1 if t["name"]=="a" else .8)) as run:
            self.assertEqual(optimize(self.p)["recommendation"],"b")
            self.assertEqual(optimize(self.p,resume=True)["status"],"no_new_candidate")
            self.assertEqual(optimize(self.p,resume=True)["baseline"],"b")
            self.assertEqual(run.call_count,24)

    def test_unstable(self):
        self.p.write_text(json.dumps(self.plan))
        seq=iter([.7]*4+[1.01]*4)
        with patch("hybridrsi.experiment._run",side_effect=lambda t,*_:sample(1 if t["name"]=="a" else next(seq))):
            self.assertEqual(optimize(self.p)["recommendation"],"a")

    def test_calibration(self):
        self.p.write_text(json.dumps(self.plan))
        counts=iter([1,1.08,1.08,1]*2+[1]*8)
        with patch("hybridrsi.experiment._run",side_effect=lambda t,*_:sample(next(counts) if t["name"]=="a" else .96)):
            d=optimize(self.p)["decisions"][0]
            self.assertFalse(d["accepted"])
            self.assertAlmostEqual(d["noise_floor"],.08)

    def test_prefill(self):
        for t,x in zip([self.plan["baseline"],self.plan["candidates"][0]],["64","1024"]):
            t["cmd"]=["python","-m","hybridinfer.bench","--prefill-chunk",x]
        self.p.write_text(json.dumps(self.plan))
        with patch("hybridrsi.experiment._run") as run:
            self.assertIn("TTFT",optimize(self.p)["decisions"][0]["reason"])
            run.assert_not_called()
