import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import os

from hybridrsi.coder import coding_agent
from hybridrsi.council import preflight
from hybridrsi.evolution import evolve
from hybridrsi.evolve41 import load_version
from hybridrsi.session import command
from hybridrsi.updates import method_change


class Single(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_method_mapping_requires_exact_source(self):
        from hybridrsi.report import compare_targets
        def profile(head,file):
            return dict(head=head,revision=head,file=file,start=1,
                        hotspots=[dict(name="infer",file=file,line=1,calls=3)],
                        opportunities=dict(targets=[dict(site=0,key=head,duration_us=20)]))
        row = dict(parent="default",candidate="abc",changeset=dict(tier="method",targets=[0]))
        before,after = profile("default","a.py"),profile("abc","<rsi-abc>")
        self.assertEqual(compare_targets(before,after,row)["targets"][0]["status"],"observed")
        before["hotspots"][0]["line"]=2
        self.assertEqual(compare_targets(before,after,row)["targets"][0]["status"],"unmatched")

    def test_hot_methods_and_forwarding(self):
        engine = SimpleNamespace(calc=lambda v:v+1)
        body = """HOT_METHODS = {"calc":"fast"}
def fast(old,v):
    return old(v) if v<0 else v+2
"""
        preflight(body,"test",{"bindings":1},set())
        sites,plan = load_version(body, engine)
        with sites.bind(plan.bindings,seen=set()):
            self.assertEqual(engine.calc(1),3)
            self.assertEqual(engine.calc(-1),0)
        self.assertEqual(sites.capture_calls["calc"], dict(invocations=2,original_calls=1))
        self.assertEqual(engine.calc(1),2)

    def test_incompatible_diff_never_restarts(self):
        for i in [0,1]:
            folder = self.root/str(i)
            folder.mkdir()
            (folder/"adapter.py").write_text(f"class E:\n    size={i}\n    def infer(self,r):return r")
        with self.assertRaisesRegex(ValueError,"requires rebuild"):
            method_change(self.root/"0",self.root/"1")

    def test_single_joint_capture_and_audit(self):
        class Backend:
            head = "default"
            contract = "test"
            def profile(self):
                return dict(head=self.head,hotspots=[
                    dict(kind="kernel_sum_us", name=f"k{i}",value=100 if self.head=="default" else 80)
                    for i in range(2)], timeline_unit="us/token", timeline=[
                    dict(id=i,site=i,start_us=0,duration_us=100,stream=i) for i in range(2)])
            def trial(self,body,path,row):
                row.update(stage="validation",validation=dict(gain=.02))
            def commit(self,digest):
                self.head=digest

        module=self.root/"provider.py"
        module.write_text("""count=0
def respond(q):
    global count
    count+=1
    assert 'timeline' not in q['profile']
    assert q['profile']['opportunities']['timeline']['joint'][0]['savings_us']==30
    if q['action']=='analyze':
        assert count==1
        return dict(site=0,partner=1,why='parallel pair',name='joint')
    assert count==2 and len(q['profile']['selected'])==2
    return dict(source='x=1', why='joint')
""")
        for key,value in (("RSI_REVIEWERS",""),("RSI_MINDIE","0")):
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__,key,os.environ[key])
            else:
                self.addCleanup(os.environ.pop,key,None)
            os.environ[key]=value
        provider=coding_agent(str(module),self.root,lambda:60)
        result=evolve(Backend(),provider,self.root,1,lambda:60)
        self.assertEqual(result["accepted"],1)
        row=json.loads((self.root/"decision-0.json").read_text())
        self.assertEqual(row["changeset"]["targets"],[0,1])
        detail=command(SimpleNamespace(action="inspect",run=self.root,site=1,capture=row["capture"]))
        self.assertEqual(detail["evidence"]["name"],"k1")
        delta=json.loads((self.root/"rounds/R0000/local_metrics.json").read_text())
        self.assertAlmostEqual(delta["targets"][0]["gain"],.2)
