import json
from pathlib import Path
import tempfile
import unittest

from hybridrsi.campaign import plan
from hybridrsi.experiment import _digest, _source


class Cycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = json.loads((Path(__file__).parents[1]/"examples/campaign.json").read_text(encoding="utf8"))

    def review(self):
        return plan(self.spec, history=self.root, base=self.root, upstream=self.root, waiting=True)

    def test_waiting_never_executes(self):
        self.spec["candidates"][0]["cmd"] = ["nonexistent"]
        result = self.review()
        self.assertEqual(result["mode"], "cpu-only")
        self.assertFalse(result["promotion"])
        self.assertEqual(result["candidates"][0]["next_step"],"define-control")
        self.assertTrue(any("HybridRSI" in item["references"] for item in result["lessons"]))
        self.assertNotIn("nonexistent", json.dumps(result))

    def test_failure_scoped_by_scenario_gates_and_sources(self):
        self.spec["baseline"] = {"name":"stock"}
        f = self.root/"engine.py"
        f.write_text("v = 1")
        sources = [_source(t,self.root) for t in (self.spec["baseline"],self.spec["candidates"][0])]
        report = dict(folder="r",baseline="stock",scenario=self.spec["scenario"],gates=self.spec["gates"],
                      decisions=[dict(name="attention",accepted=False,reason="run failed quality check",
                                      source_digests=sources),
                                 dict(name="moe",accepted=False,cases=[
                                     dict(case=["repeat",6144,4],passed=False,
                                          rejections=["max_p95_growth","min_gain"])])])
        path = self.root/_digest(self.spec["scenario"])[:20]/"r"
        path.mkdir(parents=True)
        (path/"result.json").write_text(json.dumps(report),encoding="utf8")
        (path/"plan.json").write_text(json.dumps(self.spec),encoding="utf8")
        current = self.review()
        self.assertEqual(current["candidates"][0]["next_step"],"isolate-failure")
        self.assertEqual(current["candidates"][1]["next_step"],"inspect-slowest-case")
        f.write_text("v = 2")
        changed = self.review()
        self.assertEqual(changed["candidates"][0]["next_step"],"recheck-quality")
        self.assertIn("tail",{x["tag"] for x in changed["lessons"]})
        self.spec["gates"]["min_gain"] = .01
        self.assertFalse(self.review()["history"])

    def test_invalid_topic(self):
        self.spec["topics"] = ["unlisted"]
        with self.assertRaises(ValueError):
            self.review()

    def test_external_negative_results_need_matching_artifact(self):
        from hashlib import sha256
        f = self.root/"sample.csv"
        f.write_bytes(b"case,correct\nmixed,0\n")
        item = dict(issue="quality",cases=[["mixed",4]],file=f.name,
                    sha256=sha256(f.read_bytes()).hexdigest())
        self.spec["candidates"][0]["observations"] = [item]
        result = self.review()
        self.assertEqual(result["candidates"][0]["next_step"],"recheck-quality")
        self.assertEqual(result["candidates"][0]["failed_cases"],[["mixed",4]])
        self.assertFalse(result["promotion"])
        item["issue"] = "memory"
        self.assertEqual(self.review()["candidates"][0]["next_step"],"check-memory-by-stage")
        f.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError,"unverified"):
            self.review()
        item["file"] = "../sample.csv"
        with self.assertRaisesRegex(ValueError,"unverified"):
            self.review()
