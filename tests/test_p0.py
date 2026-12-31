import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hybridrsi.evolve41 import Replica
from hybridrsi.profiling import attach, finish_probe
from hybridrsi.timing import Timing


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.w = Mock()
        self.w.cache.match.side_effect = len
        inner = SimpleNamespace(sites=None, w=self.w, e=SimpleNamespace(device="cpu"))
        self.r = Replica(inner, [], 0, lambda v: v, Mock())
        self.r.snapshot_root = self.r.trace_root = self.root

    @patch("hybridrsi.evolve41.agree")
    def test_restore_exact_tokens_only(self, vote):
        for ids in ([1, 2], [2, 1], [1, 2]):
            self.r.pin(ids, "screen")
        self.assertEqual(self.w.pin.call_count, 2)
        self.assertEqual(self.w.cache.store.call_count, 2)
        path = self.w.cache.store.call_args_list[0].args[0]
        self.w.load_prefixes.assert_called_once_with([(path, [1, 2])])

    @patch("hybridrsi.evolve41.agree")
    def test_other_rank_missing_rebuilds_everywhere(self, vote):
        self.r.pin([1, 2], "screen")
        vote.side_effect = [None, None, RuntimeError("decode update refused by ranks [3]")]
        self.r.pin([1, 2], "screen")
        self.w.unpin.assert_called_once()
        self.assertEqual(self.w.pin.call_count, 2)

    @patch("hybridrsi.evolve41.agree")
    def test_device_fault_is_fatal(self, vote):
        self.r.pin([1, 2], "screen")
        self.w.load_prefixes.side_effect = RuntimeError("NPU failure")
        vote.side_effect = [None, RuntimeError("decode update refused by ranks [0]")]
        with self.assertRaises(RuntimeError):
            self.r.pin([1, 2], "screen")
        self.w.unpin.assert_not_called()

    @patch("hybridrsi.evolve41.agree")
    def test_cross_round_kv(self, vote):
        self.w.cache.identity = "model-v1"
        for index, ids in [(0,[1]), (0,[1]), (1,[2]), (0,[1])]:
            self.r.ensure_prefix(index, ids, "screen")
        self.assertEqual(self.r.kv_stats, dict(resident=1, restored=1, cold=2, invalid=0))
        self.w.cache.identity = "model-v2"
        self.r.references[0] = "stale"
        self.r.ensure_prefix(0,[1],"screen")
        self.assertNotIn(0, self.r.references)
        self.assertEqual(self.r.kv_stats["cold"], 3)

    @patch("hybridrsi.evolve41.agree")
    def test_partial_rank_miss_restores_all(self, vote):
        self.w.cache.identity = "stable"
        self.r.ensure_prefix(0,[1],"screen")
        vote.side_effect = [RuntimeError("inconsistent decode update across ranks")] + [None]*4
        self.r.ensure_prefix(0,[1],"screen")
        self.assertEqual(self.r.kv_stats["restored"], 1)

    def test_exclusive_times(self):
        t = Timing(self.root/"times", iter([0, 1, 3, 5, 6, 8]).__next__)
        with self.assertRaises(ValueError), t.measure("trial"):
            with t.measure("switch"):
                raise ValueError()
        data = t.summary()
        self.assertEqual(data["switch"]["seconds"], 2)
        self.assertEqual(data["trial"]["seconds"], 3)
        self.assertEqual(data["coordination"]["seconds"], 3)
        self.assertFalse(json.loads((self.root/"times").read_text().splitlines()[0])["ok"])

    def test_shape_and_rank_counter_coverage(self):
        d = self.root/"msprof"/"default"
        d.mkdir(parents=True)
        csv = d/"op_summary.csv"
        csv.write_text("Op Name,Device ID,Task Duration(us),Input Shapes,aic_mac_ratio,L2Cache Hit Rate(%)\n"
                       "A,0,3,s,0.9,40\nA,0,1,s,0.5,N/A\nA,0,1,t,nan,120\nA,1,1,s,-1,90\n")
        csv.with_suffix(".json").write_text(json.dumps(dict(head="default", scope={})))
        rows = attach(dict(head="default", hotspots=[]), self.root, {})["hotspots"]
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[0]["counters"]["aic_mac_ratio"], .8)
        self.assertIn(.75, rows[0]["coverage"].values())
        self.assertEqual(len(rows[0]["hypotheses"]), 2)
        self.assertFalse(rows[1]["counters"])

    @patch("hybridrsi.profiling.start_probe", side_effect=ImportError())
    def test_missing_profiler_still_replays(self, start):
        self.r.metric = "Memory"
        self.r.witness = Mock(return_value=True)
        self.assertEqual(self.r.counters(0)["status"], "unavailable")
        self.r.witness.assert_called_once()
        self.r.witness.return_value = False
        with self.assertRaises(RuntimeError):
            self.r.counters(0)

    def test_no_counter_is_not_zero(self):
        (self.root/"kernel_details.csv").write_text("Name,Duration(us)\nMatMul,4\n")
        self.assertEqual(finish_probe(Mock(), self.root)["status"], "no_counters")
