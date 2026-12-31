import unittest

from hybridrsi.experiment import evaluate_replays


def reports():
    return [[dict(model="m", device="npu", rep=i, order=(i+j)%2, accuracy=1, passed=True,
             results=[dict(case="decode", length=6144, batch_size=1, accuracy=1, passed=True,
                           tpot_ms=1 - 0.1*j, p95_ms=2, prefix_hit_rate=.98, tokens=32,
                           checked_tokens=36, input_digest="x", output_digest="y",
                           timing_scope="decode")]) for j in range(2)] for i in range(4)]


class Replays(unittest.TestCase):
    def test_screen(self):
        result = evaluate_replays(reports(), {"min_prefix_hit": .95})
        self.assertTrue(result["screen_passed"])
        self.assertNotIn("accepted", result)
        self.assertFalse(evaluate_replays(reports(), {"min_prefix_hit": 1})["screen_passed"])

    def test_invalid_evidence(self):
        for key, value in [("order", 0), ("rep", 1), ("checked_tokens", 31),
                           ("input_digest", "different"), ("timing_scope", "")]:
            trial = reports()
            report = trial[0][1]
            (report if key in report else report["results"][0])[key] = value
            with self.assertRaises(ValueError):
                evaluate_replays(trial, {})
