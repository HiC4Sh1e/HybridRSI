from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from hybridrsi.distributed_trace import merge
from hybridrsi.hardware import calibrate
from hybridrsi.roofline import estimate
from hybridrsi.scaling import measure,ratios
from hybridrsi.kernel_probe import read_stages,diagnose
from hybridrsi.evolution import evolve


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_optional_msopprof(self):
        from hybridrsi.kernel_probe import run_msopprof
        with patch("hybridrsi.kernel_probe.subprocess.run") as run:
            run_msopprof(["runner"],"mx_mega",self.root/"op")
            self.assertIn("--launch-count=1",run.call_args.args[0])
            self.assertIn("--kernel-name=mx_mega",run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["timeout"],60)

    def test_fused_work_bound(self):
        from hybridrsi.roofline import assess
        p = dict(hotspots=[dict(kind="kernel_sum_us",name="fused",value=10)],
                 opportunities=dict(capacities={"BF16":dict(flops_s=1e6,bytes_s=1e6)}))
        work = dict(flops=8,bytes=6,dtype="BF16",basis="per window")
        self.assertEqual(assess(p,0,work)["headroom_us"],2)
        self.assertNotIn("headroom_us",assess(p,0,dict(work,dtype="FP8")))

    def test_graph(self):
        def part(rank, nodes):
            return dict(rank=rank,origin="1798461090529387.862",tokens=1,coverage={},
                        rows=[dict(name="A"),dict(name="B")],nodes=nodes)
        a = dict(id=0,stream=0,start_us=0,duration_us=10,site=0,deps=[],
                 notify=["record",0,1,"tp","7"])
        b = dict(id=0,stream=0,start_us=11,duration_us=0,marker=True,site=2,deps=[],
                 notify=["wait",0,1,"tp","7"])
        c = dict(id=1,stream=0,start_us=12,duration_us=5,site=1,deps=[])
        parts = [part(0,[a]),part(1,[b,c])]
        m = merge(parts,0,1)
        self.assertEqual(m["sites"][0]["savings_us"][1],3)
        self.assertEqual(m["coverage"]["notify_edges"],1)
        b["notify"][3]="other"
        self.assertFalse(merge(parts,0,1)["coverage"]["cross_rank"])
        parts[1]["origin"]="1"
        with self.assertRaises(ValueError):
            merge(parts,0,1)

    def test_calibration_and_work(self):
        caps = {"BF16":dict(bytes_s=1e6,flops_s=1e6)}
        with patch("hybridrsi.hardware.inventory",return_value={}),patch(
                "hybridrsi.hardware.benchmark",return_value=caps) as bench:
            scope = dict(device="d",topology="tp")
            calibrate(self.root,scope,0)
            self.assertTrue(calibrate(self.root,scope,0)["reused"])
            bench.assert_called_once()
            calibrate(self.root,dict(scope,environment="b"),0)
            self.assertEqual(bench.call_count,2)
        row = dict(name="MatMul",dtype="DT_BF16;DT_BF16",shape="2,3;3,4",calls=2)
        self.assertEqual(estimate(row,caps,120)["roofline_us"],104)
        self.assertFalse(estimate(dict(row,name="unknown"),caps,120))

    def test_scaling_restore(self):
        pair = [(dict(n=64,hit=48),list(range(64)))]
        r = SimpleNamespace(pair=pair,inner=Mock(),references={},prepare=Mock(),
                            count=32,ref=[],plan=None,meta=dict(tokens=4))
        r.inner.profile.return_value=dict(tpot_ms=1,layer_us={"2":3})
        points=measure(r,[16,32])
        self.assertIs(r.pair,pair)
        r.prepare.assert_called_with(0)
        facts=ratios(dict(workload=dict(length=64),scaling_samples=points),
                     dict(kind="layer_us",site="2",value=12))
        self.assertEqual([x["relative_to_linear"] for x in facts],[1,2])
        r.prepare.side_effect=[RuntimeError("invalid reference"),None]
        r.log=Mock()
        self.assertEqual(measure(r,[16]),[])
        r.log.assert_called_once()
        r.prepare.side_effect=None
        r.inner.profile.side_effect=RuntimeError()
        with self.assertRaises(RuntimeError):
            measure(r,[16])
        self.assertIs(r.pair,pair)
        r.prepare.assert_called_with(0)

    def test_probe_restore(self):
        p = self.root/"stage.csv"
        p.write_text("stage,duration_us\nroute,2\n")
        self.assertEqual(read_stages(p)[0]["duration_us"],2)
        r = Mock(rank=0,head="head",required={"bindings":1})
        r.pending=(SimpleNamespace(read_stages=lambda:p),None)
        with patch("hybridrsi.rank_decode.agree"),patch.dict("sys.modules",{
                "torch":SimpleNamespace(distributed=SimpleNamespace(get_world_size=lambda:1)),
                "torch.distributed":SimpleNamespace(get_world_size=lambda:1)}):
            result=diagnose(r,"def bindings(e): return {}\ndef read_stages(): return None",self.root/"d.py")
        self.assertEqual(result["status"],"diagnostic_only")
        r.restore.assert_called_once_with("head")

    def test_how_probe(self):
        class B:
            contract="test"
            head="default"
            def profile(self):
                return dict(head=self.head,hotspots=[dict(name="fusion",ms=1)])
            def probe(self,d):
                return self.profile()
            def diagnose_kernel(self,body,path):
                return dict(status="diagnostic_only")
            def trial(self,body,path,row):
                assert body=="x=1"
            def commit(self,digest):
                self.head=digest

        def agent(q):
            if q["action"]=="analyze":
                return dict(site=0,why="observed")
            if q["how_probe_available"]:
                return dict(probe="KernelStages",why="test",source="x=2")
            self.assertEqual(q["profile"]["how_probe"]["result"]["status"],"diagnostic_only")
            return dict(source="x=1",why="new")
        result=evolve(B(),agent,self.root,1,lambda:30)
        self.assertEqual(result["accepted"],1)
        self.assertEqual(len(list(self.root.glob("how-*"))),1)
