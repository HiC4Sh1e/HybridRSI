import json
import tempfile
import unittest
from pathlib import Path

from examples.decode_plans import plans


class DecodePlans(unittest.TestCase):
    def test_two_paired_stages(self):
        a, b = plans(Path("."), "npu:1", "repeat")
        self.assertEqual(len(a["gates"]["required"]), 24)
        self.assertEqual(a["candidates"][0], b["baseline"])
        self.assertNotIn("--graph", a["baseline"]["cmd"])
        self.assertNotIn("--packed", b["baseline"]["cmd"])
        self.assertIn("--packed", b["candidates"][0]["cmd"])
        self.assertTrue(b["candidates"][0]["require_graph"])

    def test_agentx(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"counts.json"
            p.write_text(json.dumps({"rows": [{"input_tokens": i} for i in range(1, 9)]}))
            a, _ = plans(Path("."), "npu:0", "agentx", traces=p)
            self.assertEqual(a["gates"]["required"], [["agentx", b, b] for b in (2, 4, 8)])
            self.assertNotIn("--prefix-hit-rate", a["baseline"]["cmd"])
