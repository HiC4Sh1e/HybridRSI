import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi.evolution import evolve, Reject
from hybridrsi.opportunity import analyze, simulate, validate
from hybridrsi.profiling import attach, device_model


def event(i, stream, start, duration, *deps):
    return dict(id=i, site=i, stream=stream, start_us=start, duration_us=duration, deps=deps)


class Opportunities(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        for key,value in {"RSI_MEMORY":str(self.out/"memory"),"RSI_MINDIE":"0"}.items():
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__,key,os.environ[key])
            else:
                self.addCleanup(os.environ.pop,key,None)
            os.environ[key] = value

    def test_overlap_shift_and_critical_join(self):
        model = simulate([event(0,0,0,150),event(1,1,0,200),event(2,2,200,30,0,1)])
        self.assertEqual(model["sites"][0]["slack_us"],50)
        self.assertEqual(model["sites"][0]["savings_us"],[0,0,0])
        self.assertEqual(model["sites"][1]["savings_us"],[20,50,50])
        self.assertEqual(model["joint"][0]["savings_us"],60)
        self.assertEqual(model["joint"][0]["synergy_us"],10)
        self.assertEqual(model["window_us"],230)

    def test_two_critical_branches(self):
        m = simulate([event(0,0,0,200),event(1,1,0,200)],2)
        self.assertEqual(m["joint"][0]["synergy_us"],30)
        for node in m["sites"].values():
            self.assertEqual(node["savings_us"],[0,0,0])
        with self.assertRaises(ValueError):
            simulate([event(0,0,0,10,1)])
        with self.assertRaises(ValueError):
            simulate([event(0,0,0,20),event(1,0,10,10)])

    def test_live_csv_offset_and_missing(self):
        p = self.out/"kernel_details.csv"
        p.write_text("Name,Duration(us),Start Time(us),Stream ID\nA,150,10,0\nB,200,10,1\n")
        d = device_model(p, 4, 2)
        self.assertEqual(d["model"]["sites"][4]["savings_us"],[10,25,25])
        self.assertEqual(d["model"]["sites"][5]["slack_us"],50)
        p.write_text("Name,Duration(us)\nB,200\n")
        self.assertNotIn("model",device_model(p))

    def test_bound_offline_work_and_reuse(self):
        p = self.out/"msprof/default/kernel_details.csv"
        p.parent.mkdir(parents=True)
        scope = dict(model="m",device="d")
        p.write_text("Name,Duration(us),Input Data Types\nCast,80,f16\n")
        meta = dict(head="default",scope=scope,work={"0":dict(name="Cast",flops=100,bytes=100)},
                    calibration={"f16":dict(flops_s=1e7,bytes_s=2e6)},timeline=[event(0,1,0,80)],tokens=2)
        p.with_suffix(".json").write_text(json.dumps(meta))
        r = attach(dict(head="default",hotspots=[{}]),self.out,scope)
        a = analyze(r,self.out,scope)["opportunities"]
        self.assertEqual(a["targets"][1]["headroom_us"],30)
        self.assertEqual(a["targets"][1]["simulation"]["savings_us"],[4,12,20])
        self.assertTrue(a["targets"][1]["signals"])
        h = dict(r["hotspots"][1],value=90)
        b = analyze(dict(hotspots=[h]),self.out,scope)["opportunities"]["targets"][0]
        self.assertEqual(b["historical_gap_us"],10)
        self.assertEqual(b["headroom_us"],40)
        c = analyze(dict(hotspots=[h]),self.out,dict(scope,device="other"))["opportunities"]
        self.assertNotIn("roofline_us",c["targets"][0])

    def test_scaling_and_skew(self):
        def report(n,t):
            profile = dict(head="default",workload=dict(length=n),hotspots=[
                dict(kind="layer_us",site="24",value=t),dict(kind="layer_us",site="28",value=10)],
                ranks=[dict(layer_us={"24":v,"28":10}) for v in (10,10,20)])
            return analyze(profile,self.out,dict(model="m",workload=n))["opportunities"]["targets"][0]
        report(16,10)
        x = report(64,80)
        self.assertEqual(x["scaling"][0]["time_ratio"],8)
        self.assertEqual(x["rank_gap_us"],10)
        self.assertEqual(x["peer_gap_us"],35)

    def test_roi_overrides_votes_and_routes_how(self):
        backend = Fake()
        def agent(q):
            if q["action"] == "analyze":
                self.assertEqual(q["phase"],"WHERE")
                self.assertIn("optimization-target-selection",q["skill"])
                cheap = q["role"] == "communication"
                return dict(site=int(cheap),why="evidence",confidence=.6 if cheap else 1,
                            gain_us=5 if cheap else 10,cost_s=1 if cheap else 20)
            self.assertEqual(q["phase"],"HOW")
            self.assertIn("communication-analysis",q["skills"])
            self.assertEqual(q["direction"]["site"],1)
            return dict(source="x=1",why="test")
        self.assertEqual(evolve(backend,agent,self.out,1,lambda:60)["accepted"],1)

    def test_probe_bounded_and_no_blind_edit(self):
        b = Fake()
        def agent(q):
            self.assertEqual(q["action"],"analyze")
            return dict(site=0,why="missing data",probe="Memory")
        self.assertEqual(evolve(b,agent,self.out,1,lambda:60)["attempts"],0)
        self.assertEqual(b.probes,1)
        self.assertTrue((self.out/"insufficient.json").exists())

    def test_probe_reanalysis_and_joint(self):
        b = Fake()
        def agent(q):
            if q["action"] == "analyze":
                if "probe_request" not in q["profile"]:
                    return dict(site=0,why="masked")
                return dict(site=0,partner=1,why="both",cost_s=5)
            self.assertEqual(q["direction"]["predicted_us"],60)
            self.assertIn("communication-analysis",q["skills"])
            return dict(source="x=1",why="combined")
        self.assertEqual(evolve(b,agent,self.out,1,lambda:60)["accepted"],1)
        self.assertEqual(b.probes,1)

    def test_latent_restored_then_combined(self):
        b = Fake()
        def trial(body,path,row):
            if not row["combines"]:
                row.update(stage="screen",screen=dict(gain=0),local_samples=dict(
                    before=[20,21,22],after=[15,16,17],boundary="layer"))
                raise Reject("min_gain")
        b.trial = trial
        def agent(q):
            if q["action"] == "analyze":
                return dict(site=1,why="test")
            if not q["pool"]:
                return dict(source="x=1",why="test")
            self.assertTrue(q["pool"][0]["latent"])
            self.assertEqual(q["history"][0]["outcome"],"latent")
            self.assertTrue(b.restored)
            return dict(source="x=2",why="combine",combines=[q["pool"][0]["candidate"]])
        self.assertEqual(evolve(b,agent,self.out,2,lambda:60)["accepted"],1)
        self.assertEqual(json.loads((self.out/"pool.json").read_text()),[])

    def test_history_calibrates_cost_and_confidence(self):
        from hybridrsi.opportunity import rank
        profile = analyze(Fake().profile(), self.out, None)
        v = dict(site=1, name="comm", confidence=.75, cost_s=1)
        key = profile["opportunities"]["targets"][1]["key"]
        rank(v,dict(profile=profile,history=[dict(target_key=key,strategy="comm",
                                                  accepted=False,cost_s=50)]))
        self.assertAlmostEqual(v["probability"],1/3)
        self.assertAlmostEqual(v["roi"],1/3)
        self.assertEqual(v["cost_samples"],1)

    def test_skills_have_frontmatter_and_payload(self):
        from hybridrsi.opportunity import skill
        for name in ("runtime-probe","optimization-target-selection","optimization-review",
                     "ascend-kernel-analysis","communication-analysis","fused-kernel-analysis"):
            header,body = skill(name).split("---\n")[1:]
            self.assertTrue(header.startswith("name: "+name+"\ndescription: "))
            self.assertIn("#",body)

    def test_epoch_precision_and_real_overlap(self):
        path = self.out/"kernel_details.csv"
        header = "Name,Duration(us),Start Time(us),Stream ID\n"
        for origin in ("0", "1798462149311037"):
            path.write_text(header+f"A,0.101,{origin}.001\t,1\nB,0.2,{origin}.102,1\n")
            d = device_model(path, tokens=2)
            self.assertEqual(d["timeline_status"], "stream_estimate")
            self.assertAlmostEqual(d["model"]["window_us"], .301)
            site = next(i for i,r in enumerate(d["rows"]) if r["name"] == "A")
            self.assertAlmostEqual(d["model"]["sites"][site]["savings_us"][1], .01515)
        for t in (origin+".050", "N/A", "NaN", "Infinity"):
            path.write_text(header+f"A,0.101,{origin}.001,1\nB,0.2,{t},1\n")
            d = device_model(path)
            self.assertEqual(d["timeline_status"], "unusable_timestamps")
            self.assertTrue(d["timeline_error"])
            self.assertNotIn("model", d)

    def test_raw_l2_paired_accesses(self):
        path = self.out/"kernel_details.csv"
        path.write_text("Name,Duration(us),aiv_read_local_l2_hit,aiv_read_local_l2_miss,"
                        "aiv_read_local_l2_victim,aic_write_local_l2_hit,aic_write_local_l2_miss\n"
                        "A,1,1,1,88,0,0\nA,2,1,7,9,0,N/A\nA,3,7,N/A,0,0,0\n")
        row = device_model(path)["rows"][0]
        self.assertEqual(row["counters"], {"aiv_read_local_l2_hit_ratio": .2})
        self.assertEqual(row["coverage"]["aiv_read_local_l2_hit_ratio"], .5)

    def test_fused_how_routing(self):
        from hybridrsi.opportunity import how
        fused = "fused-kernel-analysis"
        for symbol in ("_Z22mx_mega_tp8_tp8_kernel", "ag_indexed_layer_hc_mx8_comm",
                       "ag_kernel_normal_hc_mx8","run_fused_hc","FlashAttentionFusion"):
            self.assertIn(fused, how(dict(role="compute",evidence=dict(name=symbol))))
        v = dict(role="compute",evidence=dict(name="MatMul"))
        self.assertNotIn(fused, how(v))
        self.assertIn("ascend-kernel-analysis", how(v))
        skills = how(dict(v,partner=1),[v["evidence"],dict(name="run_fused_hc")])
        self.assertEqual(set(skills), {fused,"communication-analysis","optimization-review","optimization-hypothesis","failure-attribution"})
        with self.assertRaises(ValueError):
            validate(dict(fused="false"),Fake().profile())

        def agent(q):
            if q["action"] == "analyze":
                return dict(site=1, fused=True, why="confirmed fused dispatch")
            self.assertIn(fused, q["skills"])
            return dict(source="x=1",why="test")
        self.assertEqual(evolve(Fake(),agent,self.out,1,lambda:60)["accepted"],1)

    def test_invalid_claims(self):
        for v in (dict(cost_s=0),dict(gain_us=float("nan")),dict(probe="bad"),dict(partner=0)):
            with self.assertRaises(ValueError):
                validate(dict(site=0,**v),Fake().profile())


class Fake:
    contract = "test"
    probes = 0
    head = "default"

    def profile(self):
        return dict(head=self.head,hotspots=[dict(name="attention"),dict(name="hccl")],
                    timeline=[event(0,0,0,150),event(1,1,0,200)],timeline_unit="us/token")

    def probe(self, target):
        self.probes += 1
        return self.profile()

    def trial(self, body, path, row):
        row.update(stage="screen",screen=dict(gain=.01))

    def commit(self, digest):
        self.head = digest

    def restore(self, head):
        self.restored = head == self.head
