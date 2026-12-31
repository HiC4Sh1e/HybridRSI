import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hybridrsi.coder import coding_agent
from hybridrsi.council import Directions, ROLES
from hybridrsi.opportunity import analyze, rank
from hybridrsi.evolution import evolve, Reject
from hybridrsi.evolve41 import Replica
from hybridrsi.outer import Plan


class Decisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.setenv("RSI_MEMORY",str(self.root/"memory"))
        self.setenv("RSI_MINDIE","0")

    def setenv(self,key,value):
        if key in os.environ:
            self.addCleanup(os.environ.__setitem__,key,os.environ[key])
        else:
            self.addCleanup(os.environ.pop,key,None)
        os.environ[key]=value

    def profile(self, rank_id=1,length=64):
        return analyze(dict(head="default",revision="r",workload=dict(length=length),
                       hotspots=[dict(kind="kernel_sum_us",name="A",device=str(rank_id),
                                      calls=rank_id,value=100)],
                       timeline=[dict(id=0,stream=0,start_us=0,duration_us=100,site=0)],
                       timeline_unit="us/token"),self.root,None)

    def test_device_changes_do_not_reset_learning(self):
        a,b,c = [p["opportunities"]["targets"][0] for p in
                 (self.profile(),self.profile(6),self.profile(6,32))]
        self.assertEqual(a["key"],b["key"])
        self.assertNotEqual(a["observation_id"],b["observation_id"])
        self.assertNotEqual(a["key"],c["key"])
        v = dict(name="copy",site=0,mechanism="eliminate copy",reduction=.1,gain_us=70,cost_s=2)
        rank(v,dict(profile=self.profile()))
        self.assertEqual(v["predicted_us"],10)
        self.assertEqual(v["probability"],.5)
        failures = [dict(hypothesis=v["hypothesis"],parent="default",accepted=False,cost_s=9)]*3
        v.update(name="renamed")
        rank(v,dict(profile=self.profile(6),history=failures,head="default"))
        self.assertTrue(v["cooling"])
        self.assertEqual(v["probability"],.2)
        self.assertEqual(v["predicted_cost_s"],9)
        v.update(mechanism="prefetch")
        rank(v,dict(profile=self.profile(6),history=failures,head="default"))
        self.assertFalse(v["cooling"])

    def test_one_refinement_after_confirmation_miss(self):
        v=dict(site=0,name="tile")
        p=self.profile()
        rank(v,dict(profile=p))
        failed=dict(hypothesis=v["hypothesis"],parent="default",accepted=False,
                    stage="confirm",feedback=dict(cause="uncertain"))
        req=dict(profile=p,head="default",history=[failed]*3)
        rank(v,req)
        self.assertTrue(v["refinement"])
        self.assertFalse(v["cooling"])
        req["history"].append(dict(failed,refinement=True))
        rank(v,req)
        self.assertTrue(v["cooling"])

    def test_hidden_site_requires_evidence_even_with_manual_gain(self):
        p = self.profile()
        p["opportunities"]["targets"][0]["simulation"]["savings_us"] = [0]*3
        v = dict(name="fast",site=0,gain_us=500,cost_s=1)
        rank(v,dict(profile=p))
        self.assertTrue(v["needs_evidence"])
        self.assertIsNone(v["roi"])

    def test_reviewers_dispatch_independently_of_writer(self):
        mapping = {}
        for role in ROLES:
            path = self.root/(role+".py")
            path.write_text(f'def respond(q): return dict(name="{role}",site=0,why=q["role"])')
            mapping[role] = str(path)
        self.setenv("RSI_REVIEWERS",json.dumps(mapping))
        agent = coding_agent("current",self.root,lambda:30)
        result = Directions().analyze(agent,dict(profile=self.profile(),head="default",
                                                   action="analyze"),self.root,lambda:30)
        self.assertEqual(result["mode"],"parallel_requests")
        self.assertEqual(result["distinct"],5)
        for v in result["votes"]:
            self.assertEqual(v["why"],v["role"])
            self.assertEqual(v["name"],v["role"])

    def test_no_blind_retry_after_three_failures(self):
        b = SimpleNamespace(contract="test",restore=lambda h:None,profile=self.profile)
        def trial(body,path,row):
            row.update(stage="screen",screen=dict(cases=[dict(gain=-.1,paired_ci95=[-.2,-.01])]))
            raise Reject("slow")
        b.trial = trial
        def agent(q):
            if q["action"]=="analyze":
                return dict(site=0,name="copy",why="memory")
            return dict(source="x="+str(len(q["history"])),why="test")
        result = evolve(b,agent,self.root,15,lambda:300)
        self.assertEqual(result["attempts"],3)
        row=json.loads((self.root/"decision-2.json").read_text())
        self.assertEqual(row["feedback"]["cause"],"regression")

        journal = (self.root / "rounds.md").read_text(encoding="utf-8")
        self.assertEqual(journal.count("未晋级"), 3)
        self.assertIn("-10.0000%", journal)
        self.assertIn("slow", journal)

    def test_validation_regression_overrides_positive_screen(self):
        row = dict(screen=dict(gain=.02), validation=dict(gain=-.01, ci95=[-.02, -.001]))
        feedback = Directions.feedback(row)
        self.assertEqual(feedback["cause"], "regression")
        self.assertEqual(feedback["measured_gain"], -.01)

    def test_fatal_journal_does_not_invent_performance(self):
        def trial(body, path, row):
            raise RuntimeError("device fault")
        b = SimpleNamespace(contract="test", profile=self.profile, trial=trial)
        def agent(q):
            if q["action"] == "analyze":
                return dict(site=0, name="copy", why="memory")
            return dict(source="x=1", why="trial")
        with self.assertRaisesRegex(RuntimeError, "device fault"):
            evolve(b, agent, self.root, 1, lambda: 60)
        journal = (self.root / "rounds.md").read_text(encoding="utf-8")
        self.assertIn("device fault", journal)
        self.assertIn("无可用测量", journal)
        self.assertNotIn("正式晋级", journal)

    def replica(self):
        inner = SimpleNamespace(sites=None,e=SimpleNamespace(device="npu"),inactive=set(),
                               w=SimpleNamespace(infer=lambda r:dict(token_ids=[1,2])),
                               ensure=lambda p:p.key(),trim=lambda p:None)
        pair = [(dict(split=k,output=2),[i]) for i,k in enumerate(("screen","holdout"))]
        b=Replica(inner,pair,0,lambda v:v,lambda *a,**kw:None)
        b.witness=lambda plan:True
        b.prepare=lambda i:None
        b.profile=lambda:dict(head=b.head,hotspots=[dict(name="A",ms=1)])
        def switch(body,row):
            row["update"] = dict(tier="graph", witness=True)
            sites=SimpleNamespace(revision=row["candidate"])
            b.pending=(sites,Plan(depth=int(body[-1])+1))
            inner.sites=sites
        b.switch=switch
        self.modules={"hybridinfer":SimpleNamespace(),"hybridinfer.ds41":SimpleNamespace(digest=str)}
        return b

    def run_branch(self, success, expire=False):
        b=self.replica()
        calls=[]
        def compare(p,n,floor,stage):
            calls.append((stage,b.head,p.depth))
            aa=stage.endswith("_AA")
            gain=.003 if floor>=.002 else .001
            if stage=="holdout" and not success:
                gain=-.01
            lo,hi=(-.0001,.0001) if aa else (gain-.0001,gain+.0001)
            return dict(screen_passed=lo>floor,cases=[dict(gain=gain,paired_ci95=[lo,hi],
                        rejections=[] if lo>floor else ["min_gain"])])
        b.compare=compare
        def agent(q):
            if q["action"]=="analyze":
                return dict(site=0,name="copy",why="observed")
            self.assertEqual(q["formal_head"],"default")
            if q["history"]:
                self.assertEqual(q["accepted_source"],"def bindings(engine): return {}\nx=0")
            return dict(source="def bindings(engine): return {}\nx="+str(len(q["history"])),why="trial")
        def budget():
            return 0 if expire and calls else 400
        with patch.dict(sys.modules,self.modules),patch("hybridrsi.evolve41.agree"):
            result=evolve(b,agent,self.root,2,budget)
        self.assertEqual(result["head"],b.head)
        self.assertEqual(result["accepted"],int(success))
        self.assertEqual(result["provisional"],1 if expire else 2)
        self.assertEqual(result["head"]=="default",not success)
        journal = (self.root / "rounds.md").read_text(encoding="utf-8")
        self.assertEqual(journal.count("暂存待复测"), result["provisional"])
        self.assertEqual(journal.count("正式晋级"), int(success))
        self.assertIn("累计复测", journal)
        self.assertIn("选择原因　observed", journal)
        self.assertIn("修改说明　trial", journal)
        self.assertIn("0.1000%", journal)
        if not (success or expire):
            self.assertIn("-1.0000%", journal)
        self.assertIsNone(b.anchor)
        self.assertEqual(json.loads((self.root/"formal.json").read_text())["head"],b.head)
        self.assertEqual([x for x in calls if x[0]=="holdout"],
                         [] if expire else [("holdout","default",2)])

    def test_retry_uses_fresh_screen_and_skips_unrelated_layer(self):
        b=self.replica()
        b.pending=(None,Plan(depth=1))
        row=dict(direction=dict(evidence=dict(kind="layer_us",site="2")),changed_layers=["24"])
        calls=[]
        def compare(p,n,floor,stage):
            calls.append((stage,n))
            if stage.endswith("_AA"):
                return dict(cases=[dict(paired_ci95=[-.0001,.0001])])
            return dict(screen_passed=False,cases=[dict(paired_ci95=[-.001,.01],
                         gain=.003,rejections=["min_gain"])])
        b.compare=compare
        with patch.dict(sys.modules,self.modules),patch("hybridrsi.evolve41.agree"):
            with self.assertRaises(Reject):
                b.validate_candidate(b.pending[1],row,True)
        self.assertEqual(calls,[("screen_AA",6),("screen",6),("screen_retry",12)])
        self.assertNotIn("local_samples",row)
        self.assertIn("initial_screen",row)

    def test_chain_only_promotes_final_version(self):
        self.run_branch(True)

    def test_failed_milestone_restores_formal(self):
        self.run_branch(False)

    def test_expired_budget_discards_provisional(self):
        self.run_branch(False,True)
