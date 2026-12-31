"""Integrated replay window, review, writer, and feedback tests without an NPU."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi.evolution import evolve, Reject
from hybridrsi.profiling import device_model
from hybridrsi.opportunity import analyze, rank
from hybridrsi.council import experiences


def export(root):
    path = root/"kernel_details.csv"
    path.write_text("Name,Duration(us),Start Time(us),Stream ID,Device_id\n"
                    "mx_mega_tp8,10,101,2,4\nHcclLaunch,50,200,9,4\n")
    events = []

    def task(name, start, dur, stream, conn, model=None):
        args = {"Task Id":len(events), "Physic Stream Id":stream, "Model Id":model,
                "connection_id":conn}
        events.append(dict(name=name, ts=start, dur=dur, ph="X", args=args))

    task("MODEL_EXECUTE",100,2,1,1,63)
    task("MODEL_WAIT_COMPLETE",103,9,1,1,63)
    task("mx_mega_tp8",101,10,2,2,63)
    task("EVENT RECORD",112,1,1,3)
    task("EVENT WAIT",105,9,3,4)
    task("MEMCPY_ASYNC",114,2,3,5)
    for i,op in enumerate(("RecordEvent","StreamWaitEvent")):
        events.append(dict(name="AscendCL@aclrt"+op,ts=90+i,ph="X",
                           args=dict(event_id=42,connection_id=3+i)))
    (root/"trace_view.json").write_text(json.dumps(events))
    return path


class PathTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for key,value in {"RSI_MEMORY":str(self.root/"memory"),"RSI_MINDIE":"0"}.items():
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__,key,os.environ[key])
            else:
                self.addCleanup(os.environ.pop,key,None)
            os.environ[key] = value
        self.path = export(self.root)

    def test_graph_join_event_copy_and_bad_sidecar(self):
        d = device_model(self.path,tokens=2,expected_replays=1)
        capture = {}
        device_model(self.path,offset=15,capture=capture)
        self.assertEqual(max(n["site"] for n in capture["nodes"]),2)
        m = d["model"]
        self.assertEqual(m["window_us"],16)
        self.assertEqual(m["coverage"]["event_edges"],1)
        self.assertEqual(m["sites"][1]["savings_us"][1],1.5)
        self.assertNotIn(0,m["sites"])
        self.assertIn("dependency_error",device_model(self.path,expected_replays=2))
        (self.root/"trace_view.json").write_text("bad json")
        d = device_model(self.path)
        self.assertEqual(d["timeline_status"],"stream_estimate")
        self.assertIn("dependency_error",d)
        p = analyze(dict(hotspots=d.pop("rows"),hardware=d,timeline_unit="us/token"),
                    self.root,None)
        v = dict(site=1,confidence=.5,name="route",cost_s=5)
        rank(v,dict(profile=p))
        self.assertIsNone(v["roi"])
        self.assertTrue(v["uncertain_overlap"])
        self.assertTrue(v["needs_evidence"])

    def test_replay_to_pool_to_promotion_and_feedback(self):
        path = self.path
        class Backend:
            scope = dict(model="test", device="cpu")
            head = "default"
            contract = "test"
            restores = 0

            def profile(self):
                d = device_model(path,tokens=2)
                return dict(head=self.head,hotspots=d.pop("rows"),hardware=d,
                            timeline_unit="us/token")
            def probe(self, target):
                return self.profile()
            def trial(self, body, path, row):
                row.update(stage="screen",screen=dict(gain=.001))
                if not row["combines"]:
                    row["local_samples"] = dict(before=[10]*3,after=[8]*3,boundary="test")
                    raise Reject("min_gain")
                row["holdout"] = dict(gain=.003)
            def restore(self, head):
                self.restores += 1
            def commit(self, digest):
                self.head = digest

        b = Backend()
        def agent(q):
            p = q["profile"]
            if q["action"] == "analyze":
                if "probe_request" not in p:
                    return dict(site=1,name="route",why="probe",probe="Memory")
                self.assertEqual(p["probe_request"]["prior_evidence"]["name"],"mx_mega_tp8")
                return dict(site=1,name="combine" if q["history"] else "route",cost_s=2,
                            why="graph",confidence=.8)
            self.assertIn("fused-kernel-analysis",q["skills"])
            self.assertEqual(q["direction"]["predicted_us"],1.5)
            self.assertEqual(q["attempt"],1)
            if not q["pool"]:
                return dict(source="x=1",why="local")
            self.assertEqual(b.restores,1)
            return dict(source="x=2",why="combine",combines=[q["pool"][0]["candidate"]])

        result = evolve(b,agent,self.root,2,lambda:60)
        self.assertEqual(result["accepted"],1)
        self.assertEqual(len(experiences(self.root,b.scope)),2)
        last = json.loads(next(self.root.glob("profile-2*.json")).read_text())
        self.assertEqual(last["head"],result["head"])
        self.assertEqual(last["transition"]["attempts"],1)
        self.assertEqual(last["opportunities"]["coverage"]["historical"],2)
        self.assertEqual(json.loads((self.root/"pool.json").read_text()),[])
