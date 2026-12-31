import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from hybridrsi.council import Directions, ROLES, experiences, mindie, preflight
from hybridrsi.evolution import evolve


class Stub:
    head = "default"
    contract = "fixture"
    scope = {"model": "tiny", "machine": "cpu"}

    def profile(self):
        return dict(head=self.head, hotspots=[{"name":"foo","ms":1}])

    def trial(self, body, path, row):
        row.update(stage="validation", validation=dict(gain=.02))

    def restore(self, head):
        self.restored = head

    def commit(self, digest):
        self.head = digest


class CouncilTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Do not clear and rebuild unrelated environment variables on Windows.
        for key, value in {"RSI_MINDIE":"0", "RSI_MEMORY":str(self.root/"memory")}.items():
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                self.addCleanup(os.environ.pop, key, None)
            os.environ[key] = value
        self.out = self.root / "run"
        self.engine = Stub()

    def run_loop(self, agent):
        return evolve(self.engine, agent, self.out, 1, lambda: 60)

    def test_categories_do_not_assign_scores(self):
        d = Directions()
        self.assertEqual(d.register("New Direction"), "new_direction")
        self.assertEqual(d.register("新方向"), "新方向")
        self.assertFalse(hasattr(d, "scores"))
        self.assertNotIn("delta",d.feedback(dict(accepted=False)))

    def test_parallel_views_one_writer(self):
        barrier = threading.Barrier(len(ROLES), timeout=5)
        ids, writes = set(), []
        def provider(q):
            ids.add(q["id"])
            if q["action"] == "analyze":
                barrier.wait()
                role = q["role"]
                self.assertEqual(q["profile"]["hotspots"][0]["ms"], 1)
                q["profile"]["hotspots"].clear()
                return dict(site=0, name="novel" if role=="explorer" else "schedule",
                            why=role, confidence=1 if role=="explorer" else 0)
            writes.append(q)
            return dict(source="x=1", why="trial")
        result = self.run_loop(provider)
        self.assertEqual(len(ids), len(ROLES)+1)
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]["role"], "writer")
        self.assertEqual(writes[0]["direction"]["name"], "novel")
        self.assertEqual(len(writes[0]["reviews"]), len(ROLES))
        self.assertNotIn("scores", result)
        self.assertEqual(len(experiences(self.out, self.engine.scope)), 1)
        self.assertFalse(experiences(self.out, {"machine":"different"}))
        self.assertEqual(json.loads((self.out/"board.json").read_text())["attempts"], 1)

    def test_repair_does_not_consume_trial(self):
        calls = []
        def provider(q):
            if q["action"] == "analyze":
                if q["role"] == "compute":
                    return dict(site=0, why="no", source="bad")
                if q["role"] == "runtime":
                    raise RuntimeError("offline")
                return dict(site=0, why="ok", name="fusion")
            calls.append(q["attempt"])
            self.assertEqual(sum("error" in r for r in q["reviews"]), 2)
            return dict(source="x=1" if q["repair_error"] else "def ?", why="test")
        self.assertEqual(self.run_loop(provider)["accepted"], 1)
        self.assertEqual(calls, [1,1])

    def test_stale_writer_rejected(self):
        def provider(q):
            if q["action"] == "analyze":
                return dict(site=0, why="ok")
            return dict(source="x=1", why="change", head="old")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.run_loop(provider)
        self.assertFalse((self.out/"candidate-0.py").exists())

    def test_tampering_before_commit(self):
        self.engine.trial = lambda body, path, row: path.write_text("changed")
        def provider(q):
            if q["action"] == "analyze":
                return dict(site=0, why="ok")
            return dict(source="x=1", why="change")
        with self.assertRaisesRegex(RuntimeError, "staged source"):
            self.run_loop(provider)
        self.assertEqual(self.engine.restored, "default")
        self.assertEqual(self.engine.head, "default")

    def test_static_contract(self):
        valid = "def bindings(e): return {}"
        required = {"bindings":1}
        key = preflight(valid, "ok", required, set())
        for body in ("def bindings(): pass", "x=1", "run()\n"+valid, valid+" # noop"):
            with self.assertRaises(ValueError):
                preflight(body, "why", required, {key})

    def test_reference_unavailable(self):
        with patch("hybridrsi.council.subprocess.run", side_effect=FileNotFoundError("missing")):
            self.assertIn("unavailable", mindie(lambda: 60))

    def test_accounting_and_stagnation(self):
        from hybridrsi.council import diagnose
        base = dict(revision="a", head="b", workload="w", measured_tpot_ms=2.,
                    committed_per_round=2, per_round_ms=4.)
        after = dict(base, revision="b", measured_tpot_ms=1., committed_per_round=3, per_round_ms=3.)
        history = [dict(profile="a", accepted=False, stage="screen")]*5
        row = diagnose(base, after, history)
        self.assertTrue(row["stagnated"])
        self.assertAlmostEqual(row["yield_component_ms"]+row["round_time_component_ms"],
                               row["delta_tpot_ms"])
        self.assertNotIn("delta_tpot_ms", diagnose(base, dict(after, workload="other"), history))

    def test_mindie_cards(self):
        from types import SimpleNamespace
        sample = dict(outcome="succeeded", payload=dict(cards=[dict(ref="test")]))
        with patch("hybridrsi.council.subprocess.run", return_value=SimpleNamespace(stdout=json.dumps(sample))):
            self.assertEqual(mindie(lambda: 60)["reference"][0]["ref"], "test")
