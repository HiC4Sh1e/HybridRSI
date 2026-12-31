import tempfile
import time
import unittest
from pathlib import Path
from hybridrsi.control import Board, status, submit, aggregate, tp_plan
from hybridrsi.outer import LAYERS
from hybridrsi.source_trial import stage, run


class AgentTest(unittest.TestCase):
    def test_graph_capture_context(self):
        from campaign import create_worker
        from contextlib import contextmanager

        class Backend:
            active = False

            @contextmanager
            def inference_mode(self):
                self.active = True
                try:
                    yield
                finally:
                    self.active = False

        backend = Backend()

        def capture(config):
            self.assertTrue(backend.active)
            return config["model_dir"]

        self.assertEqual(create_worker(backend, capture, "fixture"), "fixture")
        self.assertFalse(backend.active)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.b = Board(self.root, time.time() + 10, "local")
        self.addCleanup(self.b.finish)

    def test_control(self):
        self.b.update("waiting", revision=1)
        with self.assertRaises(ValueError):
            submit(self.root, "try", "packed", "why", 0)
        submit(self.root, "profile", expected=1)
        from unittest.mock import patch

        with patch("hybridrsi.control.time.sleep", side_effect=lambda _: submit(self.root, "stop")):
            self.assertEqual(self.b.wait("base", [])["op"], "stop")
        self.assertIn("stale", status(self.root)["refused"]["error"])

    def test_expiry(self):
        self.b.state["deadline"] = time.time() - 1
        self.assertEqual(self.b.wait("base", [])["op"], "expired")

    def test_stop_priority(self):
        self.b.update("waiting", revision=1)
        submit(self.root, "try", "packed", "why", 1)
        submit(self.root, "stop")
        self.assertEqual(self.b.wait("base", ["packed"])["op"], "stop")

    def test_profile_identity(self):
        with self.assertRaisesRegex(ValueError, "another head"):
            self.b.wait("base", [], profile={"head": "stale"})

    def test_heartbeat(self):
        from unittest.mock import patch

        with patch("hybridrsi.control.time.time", return_value=time.time() + 50):
            self.assertIn("heartbeat lost", status(self.root)["alert"])

    def test_guidance(self):
        from hybridrsi.control import guidance

        p = {"host_self_ms": [[123, "model.py", 123, "decode"]]}
        self.assertIn("decode", guidance(p, 0))
        self.assertIn("rejected", guidance(p, 3))

    def test_stagnation(self):
        for i in range(3):
            self.b.decision(False, "base", {})
        self.assertTrue(status(self.root)["refresh"])
        self.b.decision(True, "winner", {})
        self.assertEqual(status(self.root)["rejected"], 0)

    def test_terminal(self):
        self.b.finish("stopped")
        with self.assertRaises(ValueError):
            submit(self.root, "stop")
        with self.assertRaises(FileExistsError):
            Board(self.root, 0, "tp8")

    def test_rank7(self):
        rows = [
            dict(
                graph_ms=i + 1,
                layer_us={str(k): i + k for k in LAYERS},
                host_fraction=0.1,
                indexed_fraction=0.4,
                accept=0.99,
            )
            for i in range(8)
        ]
        r = aggregate(rows)
        self.assertEqual(r["critical_graph_rank"], 7)
        self.assertEqual(r["skew"]["36"]["high"], 43)
        self.assertEqual(r["hot_layer"], "36")
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])

    def test_plan(self):
        self.assertEqual(tp_plan("0030000d2").key(), "0030000d2")
        for key in ["0030000d9", "1230000d2", "xx"]:
            with self.assertRaises(ValueError):
                tp_plan(key)

    def test_mutation(self):
        p = self.root / "hybridinfer"
        p.mkdir()
        (p / "adapter.py").touch()
        (p / "bench.py").touch()
        key = stage(self.root, self.root)
        (self.root / "sources" / key / "hybridinfer" / "bench.py").write_text("raise Exception()")
        with self.assertRaisesRegex(ValueError, "changed source"):
            run(self.root, key, [], time.time() + 30)
