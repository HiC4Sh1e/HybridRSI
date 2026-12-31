import tempfile
import unittest
from pathlib import Path
from hybridrsi.a3_capacity import envelope
from hybridrsi.native_evidence import FIELDS, movement, dense, project, contrast, advise
from hybridrsi.native_trial import compare, feedback
from hybridrsi.opportunity import validate, simulate
from hybridrsi.profiling import kernel_summary


class Evidence(unittest.TestCase):
    def test_inventory(self):
        memory=dict.fromkeys(range(16),65536)
        a=envelope("Atlas 900 A3 SuperPoD Compute Node","9382","Ascend910",memory)
        self.assertEqual(a["die_bytes_s"],1.6e12)
        self.assertNotIn("die_bytes_s",envelope("unknown","9382","Ascend910",memory))

    def test_counter(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"k.csv"
            f.write_text("Name,Duration(us),"+",".join(FIELDS)+"\nx,1,1,2,3,4\nx,2,2,3,4,5\n")
            h=kernel_summary(f)[0]
            self.assertEqual(movement(h),24*1024)
            h["coverage"][FIELDS[0]]=.5
            self.assertIsNone(movement(h))
        h=dict(name="aclnnMatmul_MatMul",dtype="DT_BF16;DT_BF16",shape="2,3;4,3",output_shape="2,4",calls=2)
        self.assertEqual(dense(h),96)
        self.assertIsNone(dense(dict(h,output_shape="2,5")))

    def test_substage(self):
        r=[i*10 for i in range(568)]+[0]*320
        r[568:576]=[31,32,33,34,35,36,2,8]
        self.assertEqual(sum(project([[r,r]])["project_next"][0]["substage_ticks"].values()),10)
        r[568]=52
        with self.assertRaises(ValueError):
            project([[r,r]])

    def test_contrast(self):
        def p(n):
            return dict(workload=dict(length=n),hotspots=[dict(device=i,name="fp4_chain",calls=n,value=n*3,bytes=n*4) for i in range(8)])
        self.assertEqual(contrast(p(3),p(2))["ranks"][0]["bytes_ratio"],1)

    def test_joint(self):
        events=[dict(id=i,site=i,rank=i,stream=0,start_us=0,duration_us=20,tp_chain=True) for i in range(8)]
        model=simulate(events,2)
        self.assertEqual(model["sites"][0]["exposed_us"],0)
        self.assertEqual(model["collective"]["savings_us"],[1,3,5])

    def test_review(self):
        p=dict(native_guidance=dict(queue=[dict(target="x")]))
        with self.assertRaises(ValueError):
            validate({},p)
        validate(dict(native_review={"x":"defer pending counters"}),p)

    def test_abba(self):
        rows=[[dict(tpot_ms=v,prompt_digest=i,token_ids=[1],commits=[1],reference_ok=True) for i in ("ax0","ax1")] for v in (4,3,3,4)]
        self.assertTrue(compare(rows)["eligible"])
        rows[1][0]["tpot_ms"]=5
        self.assertFalse(compare(rows)["eligible"])
        rows[1][0]["commits"]=[2]
        with self.assertRaises(ValueError):
            compare(rows)

    def test_native_feedback(self):
        p=dict(revision="r",head="h",native_guidance=dict(queue=[dict(target="x")]))
        r=dict(revision="r",head="h",target="x",baseline_intact=True,eligible=False)
        self.assertEqual(feedback(p,r)["outcome"],"build_only")
        self.assertEqual(feedback(p,dict(r,error="fail"))["outcome"],"failed")
        with self.assertRaises(ValueError):
            feedback(p,dict(r,head="old"))

    def test_agent_context(self):
        from hybridrsi.report import publish
        from hybridrsi.routes import PROBES
        from json import loads
        spots=[dict(device=i,name="fp4_chain",calls=42,bytes=8192 if not i else 4096,
                    observed_gb_s=2,counters=dict.fromkeys(FIELDS,2 if not i else 1)) for i in range(8)]
        facts=dict(routes={k:dict(count=0,status="missing",examples=[]) for k in PROBES},
                   timeline=dict(coverage=dict(leader=0),scenarios=[dict(sites=[0,1])]),
                   targets=[dict(site=i,routes=[]) for i in range(8)])
        p=dict(revision="r",inventory={},hotspots=spots,opportunities=facts,
               ix_evidence=dict(rows=[],arithmetic=dict(ranks={i:dict(calls=42,cube=5 if not i else 2,vector=1) for i in range(8)})),
               project_trace=dict(project_next=[dict(median_ticks=99,substage_ticks=dict(index_chain=98))]),
               scaling_contrast=dict(lengths=[5,3],ranks=dict.fromkeys(range(8),{})))
        with tempfile.TemporaryDirectory() as d:
            ctx=publish(Path(d),p,{},"TPOT",[],[],{})
            report=loads(Path(ctx["report_path"]).read_text())
            self.assertEqual(len(ctx["opportunities"]["timeline"]["scenarios"]),1)
            self.assertEqual(ctx["opportunities"]["routes"]["scaling"]["status"],"contrast_only")
            queue=report["native_guidance"]["queue"]
            self.assertTrue(queue[0]["target"].endswith("::ix_chain"))
            self.assertEqual(queue[1]["traffic_over_median"],2)
            self.assertEqual(queue[1]["work_over_peer_median"],dict(cube=2.5,vector=1))
            self.assertNotIn("candidate",queue[1])
            with self.assertRaises(ValueError):
                validate(dict(native_review={queue[0]["target"]:"probe"}),ctx)
            validate(dict(native_review={r["target"]:"probe" for r in queue}),ctx)
