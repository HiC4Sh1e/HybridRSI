from unittest import TestCase
from hybridrsi.latency import delivery_metrics


class Delivery(TestCase):
    def test_arrival_amortization_and_clipped_last_round(self):
        row = dict(ttft_ms=5.,packets=[[11.,6],[17.,2]],draft_width=5,kept=[6,5])
        m = delivery_metrics([row])
        self.assertEqual(m["itl_samples"],8)
        self.assertEqual(m["itl_mean_ms"],1.5)
        self.assertEqual(m["amortized_itl_mean_ms"],1.5)
        self.assertEqual(m["itl_p50_ms"],0)
        self.assertEqual(m["itl_p95_ms"],6)
        self.assertEqual(m["amortized_itl_p95_ms"],3)
        self.assertEqual(m["zero_itl_fraction"],.75)
        self.assertEqual(m["acceptance"],.7)
        self.assertEqual(m["raw_acceptance"],.9)
        self.assertEqual(m["emitted_per_packet"],4)

    def test_nondraft_chunking_and_single_token(self):
        one = dict(ttft_ms=9.,packets=[])
        m = delivery_metrics([one])
        self.assertIsNone(m["itl_p95_ms"])
        self.assertIsNone(m["acceptance"])
        m = delivery_metrics([one,dict(ttft_ms=1.,packets=[[3.,2],[6.,1]])])
        self.assertEqual(m["itl_p95_ms"],3)
        self.assertEqual(m["itl_p50_ms"],2)
        self.assertIsNone(m["raw_acceptance"])

    def test_inconsistent_credits_and_time(self):
        row = dict(ttft_ms=10.,packets=[[11.,2],[12.,1]],draft_width=5,kept=[2,2])
        for r in (dict(row,kept=[3,2]),dict(row,kept=[2,7]),dict(row,kept=[2]),
                  dict(row,ttft_ms=13.),dict(row,kept=[1,2])):
            with self.assertRaises(ValueError):
                delivery_metrics([r])
        with self.assertRaises(ValueError):
            delivery_metrics([row,dict(ttft_ms=1.,packets=[[2.,1]])])
