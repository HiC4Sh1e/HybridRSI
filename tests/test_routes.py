import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from hybridrsi import native_a3, opportunity, routes


class Attribution(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"run"
        env = mock.patch.dict(os.environ, RSI_MEMORY=tmp.name, RSI_REVIEWERS="", RSI_MINDIE="0")
        env.start()
        self.addCleanup(env.stop)

    def test_nine_routes(self):
        rows = [dict(kind="kernel_sum_us",name=n,value=t) for n,t in
                zip(["FusedCopy","other","tail"],[100,100,10])]
        rows[0].update(dtype="BF16",flops=10000,bytes=1000,stages={"a":.5},
                       reference_us=50,work_ratio=1.5)
        events = [dict(id=i,site=i,start_us=100 if i==2 else 0,duration_us=h["value"],
                       rank=int(i>0),stream=0,deps=[0] if i==2 else []) for i,h in enumerate(rows)]
        p = dict(head="a",hotspots=rows,timeline=events,timeline_tokens=2,
                 calibration={"BF16":dict(flops_s=1e9,bytes_s=1e9)})
        facts = opportunity.analyze(p,self.out,dict(device="fake"))["opportunities"]
        t = facts["targets"][0]
        self.assertEqual(set(t["routes"]),set(routes.PROBES))
        self.assertEqual(t["simulation"]["exposed_us"],0)
        self.assertEqual(t["simulation"]["slack_us"],0)
        self.assertEqual(t["roofline_us"],10)
        self.assertTrue(t["links"][0]["cross_rank"])
        self.assertEqual(facts["timeline"]["joint"][0]["savings_us"],15)
        p.update(timeline=events,diagnostic_only=True)
        f = opportunity.analyze(p,self.out,None)["opportunities"]
        self.assertNotIn("joint",f["targets"][0]["routes"])
        with self.assertRaises(ValueError):
            opportunity.simulate(events+[events[0]])

    def loop(self,route,value=8):
        model = SimpleNamespace(draft=lambda:10)
        hi = SimpleNamespace(infer=lambda:model.draft())
        provider = self.out.parent/"agent.py"
        source = 'HOT_METHODS={"draft":"fast"}\ndef fast(old): return '+str(value)+'\n'
        provider.write_text(f"""
def respond(q):
    if q["action"]=="analyze":
        return dict(site=0,name="draft",why="measure growth",requires=[{route!r}])
    return dict(source={source!r},why="reduce draft work")
""")
        def finish(*args):
            return dict(rows=[dict(kind="kernel_sum_us",device="0",name="draft",value=100,calls=1)])
        with mock.patch.object(native_a3.profiling,"start_probe",return_value=None), \
             mock.patch.object(native_a3.profiling,"finish_probe",side_effect=finish):
            result = native_a3.run(model,hi,lambda i:hi.infer(),self.out,dict(device="fake",model="fake"),
                tokens=128,rounds=1,seconds=60,provider=str(provider),lengths={0:100,2:50})
        self.assertEqual(hi.infer(),10)
        self.assertTrue(list(self.out.glob("profile-0-probe*.json")))
        return result

    def test_scaling_to_edit(self):
        self.assertEqual(self.loop("scaling")["accepted"],1)

    def test_regression(self):
        self.assertEqual(self.loop("scaling",12)["accepted"],0)

    def test_missing(self):
        self.loop("roofline")
        reason = json.loads((self.out/"insufficient.json").read_text())
        self.assertEqual(reason["direction"]["missing_routes"],["roofline"])

    def test_ranks(self):
        for i in (9,8):
            folder = self.out/str(i)
            folder.mkdir(parents=True)
            (folder/"kernel_details.csv").touch()
        def device(path,tokens,capture):
            rank = int(path.parent.name)-8
            capture.update(origin="100",nodes=[dict(id=0,stream=0,site=0,start_us=0,
                                                     duration_us=100+rank,deps=[])])
            return dict(rows=[dict(name="gemm",device=str(rank+8))],
                        timeline_status="graph_estimate",model=dict(coverage=dict(graph_replays=1)))
        with mock.patch.object(native_a3.profiling,"device_model",side_effect=device):
            result = native_a3.profiling.rank_exports(self.out,[8,9],2)
            self.assertEqual(result["probe_rank"],1)
            self.assertEqual(result["model"]["sites"][0]["rank_busy_us"],{0:100,1:101})
            with self.assertRaises(ValueError):
                native_a3.profiling.rank_exports(self.out,[8,10],2)

    def test_trace_ticks(self):
        row = list(range(568))
        tick = native_a3.breakdown([[row,row]])
        self.assertEqual(tick["sweep"],[.5,.5])
        with self.assertRaises(ValueError):
            native_a3.breakdown([[row,row[::-1]]])

    def test_csv_to_single_agent(self):
        model = SimpleNamespace(draft=lambda:10)
        hi = SimpleNamespace(infer=lambda:model.draft())
        provider = self.out.parent/"agent.py"
        provider.write_text("""
def respond(q):
    if q["action"]=="analyze":
        p = q["profile"]
        routes = p["opportunities"]["routes"]
        assert len(routes)==9 and all(x["count"] for x in routes.values())
        assert p["leads"][0]["simulation"]["exposed_us"]==0
        return dict(site=0,partner=1,name="pair",why="parallel",requires=list(routes))
    assert q["direction"]["simulated_gain_us"]==15
    return dict(source='HOT_METHODS={"draft":"fast"}\\ndef fast(old): return 8\\n',why="test")
""")
        def start(folder,metric):
            (folder/"kernel_details.csv").write_text(
                "Device ID,Name,Stream ID,Start Time(us),Duration(us),Input Data Types\n"
                "0,FusedCopy,0,0,100,BF16\n0,second,1,0,100,BF16\n0,tail,1,100,10,BF16\n0,tail2,0,100,10,BF16\n")
            return SimpleNamespace(stop=lambda:None)
        def enrich(p,target):
            p["hotspots"][0].update(flops=10000,bytes=1000,reference_us=50,work_ratio=1.5,
                                    stages={"step":1})
        with mock.patch.object(native_a3.profiling,"start_probe",side_effect=start):
            r = native_a3.run(model,hi,lambda i:hi.infer(),self.out,dict(device="fake"),
                tokens=2,rounds=1,seconds=60,provider=str(provider),enrich=enrich,
                calibration={"BF16":dict(flops_s=1e9,bytes_s=1e9)})
        self.assertEqual(r["accepted"],1)
