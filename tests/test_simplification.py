import json
from pathlib import Path
import tempfile
import unittest

from campaign import request_plans
from hybridrsi.control import pack_profile, unpack_profile
from hybridrsi.experiment import arm_order, noise_bound, replay_floor
from hybridrsi.outer import LAYERS, Plan
from hybridrsi.source_trial import stage
from summarize import summarize


class SimplificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_snapshot_reuse_and_new_version(self):
        src = self.root / "hybridinfer"
        src.mkdir()
        (src / "adapter.py").touch()
        bench = src / "bench.py"
        bench.touch()
        keys = {stage(self.root, self.root) for _ in range(3)}
        self.assertEqual(len(keys), 1)
        bench.write_text("version = 2")
        keys.add(stage(self.root, self.root))
        self.assertEqual(len(keys), 2)
        self.assertEqual({p.name for p in (self.root / "sources").iterdir()}, keys)

    def test_snapshot_error_cleanup(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            stage(self.root, self.root)
        self.assertFalse(list((self.root / "sources").iterdir()))

    def test_profile_wire_order(self):
        row = dict(graph_ms=1, graph_host_ms=2, accept=3, indexed_fraction=4,
                   host_fraction=5, tpot_ms=6, layer_us={str(i): i for i in reversed(LAYERS)})
        self.assertEqual(pack_profile(row), [1, 2, 3, 4, 5, 6, *LAYERS])
        self.assertEqual(unpack_profile(pack_profile(row)), row)
        with self.assertRaises(ValueError):
            unpack_profile(pack_profile(row)[:-1])

    def test_calibration(self):
        self.assertEqual([arm_order(i) for i in range(4)], [(0, 1), (1, 0)] * 2)
        a, b = dict(paired_ci95=[0, .001]), dict(paired_ci95=[-.03, .01])
        self.assertEqual(noise_bound([a, b]), .03)
        self.assertEqual(replay_floor(a), .002)
        self.assertEqual(replay_floor(b), .03)

    def report(self, plans, baseline_only=False, match=True):
        events = [dict(event="case", hit=64, n=128)]
        for i, plan in enumerate(plans):
            events.append(dict(event="request", plan=plan.key(), tokens_s=100+i,
                               baseline_only=baseline_only, match=match))
        path = self.root / "events.jsonl"
        path.write_text("\n".join(json.dumps(dict(r, time=i, tag="test")) for i, r in enumerate(events)))
        return summarize(path)["cases"][0]

    def test_baseline_and_legacy_self_comparison(self):
        a = Plan()
        plans = request_plans(a, Plan())
        self.assertEqual(plans, (a,))
        for case in (self.report(plans, True), self.report([a, a])):
            self.assertTrue(case["complete"])
            self.assertTrue(case["baseline_only"])
            self.assertIsNone(case["request_speedup"])

    def test_partial_and_distinct_requests(self):
        a, b = Plan(), Plan(depth=1)
        plans = request_plans(a, b)
        self.assertEqual(plans, (a, b))
        self.assertFalse(self.report([a])["complete"])
        self.assertIsNone(self.report(plans, match=False)["request_speedup"])
        self.assertEqual(self.report(plans)["request_speedup"], 1.01)
