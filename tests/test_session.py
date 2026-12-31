import difflib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest

from hybridrsi.runtime import WorkerError
from hybridrsi.evolution import local
from hybridrsi.project import ProjectBackend, snapshot
from hybridrsi.replay import replay
from hybridrsi.runtime import Supervisor
from hybridrsi.scaffold import create_workspace, service_spec
from hybridrsi.session import command, submit


class CurrentSession(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = self.root / "engine"
        create_workspace(self.engine)
        self.spec = service_spec(self.engine)
        self.train = [{"token_ids": [1,2], "max_new_tokens": 2}]
        self.validation = [{"token_ids": [3,4], "max_new_tokens": 2}]

    def test_live_review_reprofile_edit(self):
        from time import monotonic, sleep
        with ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(local, self.spec, self.train, self.validation, "current", 2, 30)
            end = monotonic()+8
            while not (roots := list(self.engine.glob(".hybridrsi/evolve/*"))) and monotonic()<end:
                sleep(.02)
            root, = roots
            def watch():
                return command(SimpleNamespace(action="watch", run=root, timeout=6))
            def review():
                q = watch()
                self.assertEqual(q["action"], "analyze")
                detail = command(SimpleNamespace(action="inspect", run=root, site=0))
                self.assertEqual(detail["id"], q["id"])
                vote = dict(site=0, confidence=.9, why="host", name="new", fused=True)
                with self.assertRaisesRegex(ValueError,"mechanism"):
                    submit(root,q["id"],vote.copy())
                vote.update(mechanism="compute",alternative="overlap",falsify="unchanged latency")
                with self.assertRaises(ValueError):
                    submit(root, q["id"], dict(vote, source="bad"))
                submit(root, q["id"], vote)
                with self.assertRaises(ValueError):
                    submit(root, q["id"], vote)
                return q
            try:
                initial = watch()
                marker = SimpleNamespace(action="phase", run=root, id=initial["id"], phase="read")
                command(marker)
                sleep(.45)
                first = review()
                with self.assertRaises(ValueError):
                    command(marker)
                q = watch()
                self.assertEqual(q["direction"]["name"], "new")
                self.assertIn("fused-kernel-analysis",q["skills"])
                submit(root, q["id"], dict(reprofile=True, why="check repeated hotspot"))
                self.assertNotEqual(review()["revision"], first["revision"])
                q = watch()
                with self.assertRaises(ValueError):
                    submit(root, q["id"], dict(head="stale", stop=True))
                submit(root, q["id"], dict(why="negative control",
                    source="def selftest(): return True\ndef infer(e,r): return {'token_ids':[99]}"))
                self.assertTrue(watch()["done"])
                self.assertEqual(run.result()["accepted"], 0)
                timing = run.result()["timing"]
                self.assertGreater(timing["analyze_read"]["seconds"], 0)
                self.assertAlmostEqual(sum(x["percent"] for x in timing.values()), 100)
                self.assertEqual(json.loads((root/"decision-0.json").read_text())["head"], "default")
            finally:
                (root/"stop").touch()

    def test_task_disappears_during_poll(self):
        from unittest.mock import patch
        from hybridrsi.session import pending
        with patch("hybridrsi.session.load", side_effect=[PermissionError(),FileNotFoundError()]):
            self.assertIsNone(pending(self.root))
        with patch("hybridrsi.session.load", side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                pending(self.root)

    def test_project_rollback(self):
        spec = snapshot(self.spec, self.root)
        file = Path(spec.root)/"adapter.py"
        before = file.read_text()
        after = before.replace("result.append(token)", "result.append(99)")
        diff = "".join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                                           "a/adapter.py","b/adapter.py"))
        with Supervisor(spec) as resident:
            backend = ProjectBackend(resident, self.train, self.validation)
            backend.preflight(diff, "invalid tokens", set())
            import hashlib
            path = self.root/"candidate.patch"
            path.write_bytes(diff.encode())
            row = dict(candidate=hashlib.sha256(path.read_bytes()).hexdigest())
            pid = resident.status()["pid"]
            with self.assertRaisesRegex(WorkerError, "mismatch"):
                backend.install(path, row)
            backend.restore("default")
            self.assertEqual(resident.status()["pid"], pid)
            good = diff.replace("result.append(99)", "result.append(int(token))")
            path.write_bytes(good.encode())
            backend.preflight(good, "same output", set())
            row = dict(candidate=hashlib.sha256(path.read_bytes()).hexdigest())
            backend.install(path, row)
            self.assertEqual(row["update"]["tier"], "method")
            self.assertEqual(resident.status()["pid"], pid)
            backend.restore("default")
            self.assertEqual(file.read_text(), before)
            self.assertEqual(backend.profile()["head"], "default")
            with self.assertRaises(ValueError):
                backend.preflight(diff.replace("adapter.py", "../outside.py"), "unsafe", set())
            self.assertFalse((self.root/"outside.py").exists())

    def test_mean_tpot_requires_fresh_observations(self):
        engine = SimpleNamespace(measurement_metric="tpot-ms", export_state=lambda:{},
                                 health=lambda:True, import_state=lambda _:None)
        def infer(e, r):
            e.last_request_metrics = dict(tpot_ms=r)
            return {"token_ids":[1,2]}
        self.assertEqual(replay(engine, infer, [3,5])["ms"], [4])
        with self.assertRaises(ValueError):
            replay(engine, lambda e,r: {"token_ids":[1,2]}, [3])
