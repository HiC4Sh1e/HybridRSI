from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hybridrsi import EngineSpec, Supervisor, WorkerError

CODE = """from hybridinfer.models.local_verify import VerifyBlock
def selftest(): return True
graph = True
draft_width = 2
def propose(successor, anchor, width): return [0]*width
def verify(model, tokens, history, valid, width):
    ids, states = VerifyBlock(model, width)(tokens, history, valid)
    return ids + 0, states
"""
REQ = dict(token_ids=[1, 2, 1, 2], max_new_tokens=8)


@unittest.skipUnless(find_spec("hybridinfer") and find_spec("torch"), "needs the sibling engine and torch")
class Service(unittest.TestCase):
    def test_worker(self):
        with tempfile.TemporaryDirectory() as tmp, Supervisor(
                EngineSpec(tmp, "hybridinfer.adapter:create", dict(device="cpu"))) as s:
            path = Path(tmp)/"candidate.py"
            path.write_text(CODE, encoding="utf8")
            before = s.status()
            expected = s.infer(REQ)
            good = s.apply_decode("candidate.py", dict(request=REQ, expected=expected))
            self.assertEqual(good["pid"], before["pid"])
            self.assertEqual(good["decode"]["model_id"], before["decode"]["model_id"])
            self.assertEqual(good["decode"]["digest"], sha256(path.read_bytes()).hexdigest())
            reply = s.infer(REQ)
            self.assertEqual(reply["token_ids"], expected["token_ids"])
            self.assertEqual(reply["prefix_hits"], 4)
            self.assertGreater(reply["stats"]["graph_replays"], 0)
            # The same file path and tensor shapes must not reuse the previous graph.
            path.write_text(CODE.replace("ids + 0", "ids * 1").replace("[0]*width", "[1]*width"), encoding="utf8")
            updated = s.apply_decode("candidate.py", REQ)
            self.assertNotEqual(updated["decode"]["digest"], good["decode"]["digest"])
            self.assertEqual(updated["decode"]["probe"]["graph_captures"], 1)
            self.assertEqual(s.infer(REQ)["stats"]["graph_captures"], 0)
            with ThreadPoolExecutor(1) as pool, s._request:
                with self.assertRaisesRegex(WorkerError, "busy"):
                    pool.submit(s.undo_decode).result(timeout=3)
            with self.assertRaises(WorkerError):
                s.apply_decode("candidate.py", dict(request=REQ, expected=[-1]))
            for name in ("../candidate.py", "candidate.py"):
                path.write_text(CODE.replace("ids + 0", "ids + 1"), encoding="utf8")
                with self.assertRaises(WorkerError):
                    s.apply_decode(name, REQ)
                self.assertEqual(s.status()["decode"]["digest"], updated["decode"]["digest"])
            path.write_text("def selftest(): return False", encoding="utf8")
            with self.assertRaises(WorkerError):
                s.apply_decode("candidate.py", REQ)
            self.assertEqual(s.undo_decode()["decode"]["digest"], good["decode"]["digest"])
            self.assertEqual(s.infer(REQ)["prefix_hits"], 4)
            with self.assertRaises(WorkerError):
                s.undo_decode()
            path.write_text("def selftest(): return True\ndef infer(e,r): return 42", encoding="utf8")
            s.apply("candidate.py")
            self.assertEqual(s.infer(REQ), 42)
            self.assertEqual(s.undo()["decode"]["digest"], good["decode"]["digest"])
            self.assertEqual(s.restart()["decode"]["digest"], "default")
            self.assertEqual(s.infer(REQ)["prefix_hits"], 4)
            self.assertEqual(s.rollback()["pid"], good["pid"])
            self.assertEqual(s.infer(REQ)["stats"]["graph_captures"], 0)

    def test_serve(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/"code.py").write_text(CODE.replace("graph = True", "graph = False"), encoding="utf8")
            commands = [dict(op="apply_decode", path="code.py", probe=REQ), dict(op="infer", request=REQ),
                        dict(op="undo_decode"), dict(op="status"), dict(op="exit")]
            result = subprocess.run([sys.executable, "-m", "hybridrsi", "serve", "--root", root,
                                     "--factory", "hybridinfer.adapter:create", "--config", '{"device":"cpu"}'],
                                    input="".join(json.dumps(r)+"\n" for r in commands), text=True,
                                    capture_output=True, check=True, timeout=120)
            rows = list(map(json.loads, result.stdout.splitlines()))
            self.assertTrue(all(r["ok"] for r in rows), rows)
            self.assertEqual(len(rows), 5)
            self.assertGreater(rows[2]["value"]["stats"]["draft_tokens"], 0)
            self.assertEqual(rows[0]["value"]["pid"], rows[-1]["value"]["pid"])
