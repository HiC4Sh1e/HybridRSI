"""Check the real workspace copy with no editable HybridInfer installation required."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi.runtime import Supervisor
from hybridrsi.scaffold import create_workspace, service_spec


ENGINE = Path(__file__).resolve().parents[2] / "HybridInfer"


class DecodeWorkspace(unittest.TestCase):
    @unittest.skipUnless((ENGINE / "hybridinfer/adapter.py").is_file() and find_spec("torch"),
                         "needs sibling HybridInfer and CPU torch")
    def test_workspace_switch_and_restore(self):
        with TemporaryDirectory() as tmp:
            root = create_workspace(Path(tmp) / "app", ENGINE)
            self.assertTrue((root / "decode.py").is_file())
            with Supervisor(service_spec(root)) as server:
                pid = server.status()["pid"]
                probe = dict(token_ids=[1, 2, 1, 2], max_new_tokens=8)
                expected = server.infer(probe)["token_ids"]
                server.apply_decode("decode.py", probe)
                for width in (2, 0, 1):
                    reply = server.infer(dict(probe, draft_width=width))
                    self.assertEqual(reply["token_ids"], expected)
                    self.assertEqual(reply["prefix_hits"], 4)
                    self.assertEqual(reply["stats"]["graph_backend"], "torch.export")
                    self.assertGreater(reply["stats"]["graph_replays"], 0)
                    self.assertEqual(reply["stats"]["draft_width"], width)
                self.assertEqual(server.undo_decode()["pid"], pid)
                self.assertEqual(server.infer(probe)["token_ids"], expected)
