from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hybridrsi.evolution import evolve, local, Reject
from hybridrsi.evolve41 import load_version, workload, Replica
from hybridrsi.scaffold import create_workspace, service_spec


class Backend:
    contract = "test"

    def __init__(self):
        self.head = self.active = "default"
        self.profiles = []
        self.restores = []

    def profile(self):
        self.profiles.append(self.head)
        return dict(head=self.head, hotspots=[{"file": "a", "ms": len(self.profiles)}])

    def trial(self, body, path, row):
        assert self.active == row["parent"]
        self.active = row["candidate"]
        row["stage"] = "screen"
        if "fast" not in body:
            raise Reject("slow")

    def commit(self, digest):
        assert digest == self.active
        self.head = digest

    def restore(self, head):
        self.restores.append(head)
        self.active = head


class Evolution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.b = Backend()
        self.calls = []

    def agent(self, q):
        self.calls.append(q)
        if q["action"] == "analyze":
            return dict(site=0, why="measured overhead", mechanism="first" if len(q["history"])<3 else "second")
        n = len(q["history"])
        return dict(why="test", source="x = " + str(n) + (" # fast" if n == 5 else ""))

    def test_exact_three_then_success_then_retry(self):
        r = evolve(self.b, self.agent, self.root, 7, lambda: 60)
        edits = [q for q in self.calls if q["action"] == "edit"]
        self.assertEqual([q["attempt"] for q in edits], [1,2,3,1,2,3,1])
        self.assertEqual(len(set(q["profile"]["revision"] for q in edits[:3])), 1)
        self.assertEqual(len(self.b.profiles), 3)
        self.assertEqual(self.b.profiles, ["default", "default", r["head"]])
        self.assertEqual(edits[-1]["accepted_source"], "x = 5 # fast")
        self.assertEqual(self.b.restores, ["default"]*5 + [r["head"]])
        self.assertEqual(self.b.active, r["head"])
        self.assertEqual(r["accepted"], 1)
        self.assertEqual(len(list(self.root.glob("decision-*.json"))), 7)
        self.assertEqual(edits[-1]["history"][2]["next"], "profile")
        self.assertFalse((self.root / "pending.json").exists())

    def test_combination_only_from_same_parent(self):
        def trial(body, path, row):
            self.b.active = row["candidate"]
            row.update(stage="screen", screen={"gain": .01})
            if not self.b.restores:
                raise Reject("too noisy")

        def agent(q):
            if q["action"] == "analyze":
                return self.agent(q)
            n = len(q["history"])
            if n == 1:
                variant, = q["pool"]
                return dict(why="combine", source=variant["source"] + "\ny=2",
                            combines=[variant["candidate"]])
            self.assertFalse(q["pool"])
            return dict(stop=True) if n else dict(source="x=1", why="trial")

        self.b.trial = trial
        self.assertEqual(evolve(self.b, agent, self.root, 3, lambda: 60)["accepted"], 1)
        self.assertEqual(json.loads((self.root/"pool.json").read_text()), [])

    def test_bad_source_and_duplicate(self):
        def agent(q):
            return self.agent(q) if q["action"] == "analyze" else dict(why="test", source="def ?")
        result = evolve(self.b, agent, self.root, 5, lambda: 60)
        self.assertTrue(result["repairs_exhausted"])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(len(self.b.profiles), 6)
        self.assertEqual(len(list(self.root.glob("repair-*.json"))), 15)
        self.assertFalse(self.b.restores)
        self.assertIn("duplicate", (self.root/"repair-0-2.json").read_text())

    def test_failed_restore_fences_loop(self):
        with patch.object(self.b, "restore", side_effect=RuntimeError("fenced")):
            with self.assertRaisesRegex(RuntimeError, "fenced"):
                evolve(self.b, self.agent, self.root, 7, lambda: 60)
        self.assertIn("abort", (self.root/"decision-0.json").read_text())

    def test_false_attribution(self):
        with self.assertRaises(ValueError):
            evolve(self.b, lambda q: dict(site=-1, why="fake"), self.root, 1, lambda: 60)

    def test_real_worker_mismatch_then_regression(self):
        root = self.root / "engine"
        create_workspace(root)
        script = self.root / "respond.py"
        script.write_text('''def respond(q):
    if q["action"] == "analyze":
        return dict(site=0, why="overhead")
    if len(q["history"]) == 2:
        return {"stop": True}
    body = "return dict(token_ids=[99])" if not q["history"] else (
        "import time; time.sleep(.005); return e.infer(r)")
    return dict(why="probe", source="def selftest(): return True\\ndef infer(e,r): " + body)
''')
        r = local(service_spec(root), [{"token_ids":[1]}], [{"token_ids":[2]}], script, 6, 60)
        self.assertEqual(r["head"], "default")
        rows = [json.loads(p.read_text()) for p in sorted(Path(r["output"]).glob("decision*"))]
        self.assertEqual([row["stage"] for row in rows], ["witness", "screen"])
        self.assertEqual(rows[1]["attempt"], 2)
        self.assertLess(rows[1]["screen"]["gain"], 0)

    def test_versioned_source_scoped_to_capture(self):
        class Engine:
            def compute(self, x):
                return x+1
        e = Engine()
        body = """def bindings(e):
    return {'calc': (e, 'compute', lambda orig, x: orig(x)*2)}
"""
        sites, p = load_version(body, e)
        seen = set()
        with sites.bind(p.bindings, seen=seen):
            self.assertEqual(e.compute(1), 4)
        self.assertEqual(seen, {"calc"})
        self.assertEqual(e.compute(1), 2)
        self.assertEqual(sites.revision, sha256(body.encode()).hexdigest())
        self.assertNotEqual(p.graph_key, load_version(body+"\n", e)[1].graph_key)

    def test_unmatched_holdout(self):
        data = [dict(target=4096, split="screen"), dict(target=4096, split="holdout")]
        with self.assertRaises(ValueError):
            workload(data, "", lambda c: [1])
        with self.assertRaises(ValueError):
            workload(data, "8192", lambda c: [1])

    def test_slow_graph_update_still_requires_witness(self):
        from types import SimpleNamespace
        inner = SimpleNamespace(sites=None, e=SimpleNamespace(device="npu", f=lambda: None),
                                ensure=lambda p: None, inactive=set())
        replica = Replica(inner, [], 0, lambda v:v, lambda *a, **k: None)
        replica.witness = lambda p: True
        with patch("hybridrsi.evolve41.agree"), patch("hybridrsi.evolve41.max_elapsed", return_value=24.5):
            body = "def bindings(e): return {'x': (e, 'f', lambda f: f())}"
            row = {}
            replica.switch(body, row)
            self.assertEqual(row["update"]["seconds"], 24.5)
            replica.witness = lambda p: False
            with self.assertRaises(Reject):
                replica.switch(body, {})

    def test_device_spans_are_bounded_and_restore_profiler(self):
        import sys
        from hybridrsi.evolve41 import device_spans

        class Event:
            def record(self, stream):
                pass

            def elapsed_time(self, other):
                return .5

        ns = {"__name__": "engine.layer"}
        exec("def layer(): return 42", ns)
        previous = sys.getprofile()
        result = device_spans(lambda: [ns["layer"]() for _ in range(3)], None,
                              Event, lambda: None, limit=2)
        self.assertIs(sys.getprofile(), previous)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["rows"][0]["value"], 1000)
        self.assertEqual(result["rows"][0]["calls"], 2)

    def test_tp8_holdout_rejection_keeps_parent(self):
        from types import SimpleNamespace
        import sys
        from hybridrsi.outer import Plan
        inner = SimpleNamespace(sites=None, e=SimpleNamespace(device="npu"),
                                w=SimpleNamespace(infer=lambda r: {"token_ids":[1,2]}),
                                ensure=lambda p: p.key(), trim=lambda p: None)
        pair = [(dict(split=k, output=2), [i]) for i,k in enumerate(("screen","holdout"))]
        replica = Replica(inner, pair, 0, lambda v:v, lambda *a, **k: None)
        replica.witness = lambda p: True
        replica.prepare = lambda i: None
        replica.pending = (None, Plan(depth=1))
        replica.switch = lambda *a: None
        stages = []

        def compare(p, n, floor, stage):
            stages.append(stage)
            return dict(screen_passed=stage != "holdout",
                        cases=[dict(paired_ci95=[-.001,.001], rejections=["min_gain"])])
        replica.compare = compare
        modules = {"hybridinfer": SimpleNamespace(), "hybridinfer.ds41": SimpleNamespace(digest=str)}
        with patch.dict(sys.modules, modules), patch("hybridrsi.evolve41.agree"):
            with self.assertRaisesRegex(Reject, "holdout"):
                replica.trial("", None, {})
            replica.restore("default")
        self.assertEqual(stages, ["screen_AA", "screen", "confirm", "holdout_AA", "holdout"])
        self.assertEqual(replica.plan, Plan())
        self.assertIsNone(replica.pending)
