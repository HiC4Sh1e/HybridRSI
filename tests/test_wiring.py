import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from hybridrsi.coder import coding_agent
from hybridrsi.evolve41 import load_version
from hybridrsi.profiling import attach
from hybridrsi.vllm_ascend import Driver


class Wiring(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.request = dict(id="candidate", action="edit", role="writer")

    @patch("hybridrsi.coder.subprocess.run")
    def test_codex_contract_and_budget(self, run):
        def fake(args, **kw):
            self.assertIn("read-only", args)
            self.assertIn('"role": "writer"', kw["input"])
            path = Path(args[args.index("--output-last-message")+1])
            path.write_text('{"source":"x=2"}')
            return SimpleNamespace(stdout='{"usage":{"input_tokens":3,"output_tokens":2}}')
        run.side_effect = fake
        with patch.dict("os.environ", RSI_TOKEN_BUDGET="5"):
            agent = coding_agent("inbox", self.root, lambda: 60, "codex")
            self.assertEqual(agent(self.request)["source"], "x=2")
            self.assertEqual(agent.tokens, 5)
            self.assertTrue(agent(self.request)["stop"])
            run.assert_called_once()

    @patch("hybridrsi.coder.subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 1))
    def test_writer_failure_is_visible(self, run):
        with self.assertRaises(TimeoutError):
            coding_agent("codex", self.root, lambda: 60)(self.request)

    def test_msprof_identity(self):
        d = self.root / "msprof" / "default"
        d.mkdir(parents=True)
        (d/"kernel_details.csv").write_text("Name,Device_id,Duration(us)\nHCCL,0,3\nHCCL,1,1\nHCCL,0,2\n")
        (d/"kernel_details.json").write_text(json.dumps(dict(head="default", scope={"tp":2})))
        p = dict(head="default", hotspots=[])
        with self.assertRaises(ValueError):
            attach(p, self.root, {"tp":1})
        consumed = set()
        attach(p, self.root, {"tp":2}, consumed)
        attach(p, self.root, {"tp":2}, consumed)
        self.assertEqual([x["value"] for x in p["hotspots"]], [5,1])

    def test_precompile_has_inspectable_source(self):
        body = """import inspect
def precompile(e):
    e.code = inspect.getsource(bindings)
def bindings(e):
    assert e.code.startswith('def bindings')
    return {'calc': (e, 'compute', lambda orig, x: orig(x)*2)}
"""
        path = self.root / "candidate.py"
        path.write_bytes(body.encode())
        e = SimpleNamespace(compute=lambda x:x)
        load_version(body, e, path)
        with self.assertRaises(ValueError):
            load_version(body+" ", e, path)

    def test_delta_tokens(self):
        queue = []
        engine = SimpleNamespace(has_unfinished_requests=lambda: bool(queue),
            add_request=lambda rid, ids, n: queue.extend(range(n)),
            step=lambda: [SimpleNamespace(request_id="0",
                outputs=[SimpleNamespace(token_ids=[queue.pop(0)])], finished=not queue)])
        driver = Driver(engine, list, int)
        self.assertEqual(driver.infer(dict(token_ids=[5], max_new_tokens=3))["token_ids"], [0,1,2])
        self.assertGreaterEqual(driver.last_request_metrics["tpot_ms"], 0)
