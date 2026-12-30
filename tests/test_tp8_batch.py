"""Device-independent contracts for the TP8 runner and the exact execution matrix."""

from copy import deepcopy
import json
from math import ceil
from pathlib import Path
from unittest import TestCase

from hybridrsi.experiment import evaluate
from hybridrsi.feedback import validate
from hybridrsi.offline import shapes
from hybridrsi.tp8_batch import ARMS, LENGTHS, normalize, summarize, validate_cases


def sample(limit=1024):
    steps = ceil((limit - 1) / 3)
    return dict(
        event="request",
        arm="stock",
        phase="measure",
        case="mixed",
        lengths=[6144, 524288],
        hits=[6016, 524160],
        limit=limit,
        checked=[limit] * 2,
        reference_ok=True,
        eos=[0, 0],
        bad_ranks=0,
        prefill=[
            ["chunk", 1, 128, 4],
            ["ready", 1, 524160, 5],
            ["chunk", 0, 128, 6],
            ["ready", 0, 6016, 7],
        ],
        begin=0,
        end=14 + steps * 2,
        first=[9, 10],
        stamps=[10 + 2 * (i + 1) for i in range(steps)],
        rounds=steps,
        kept=[[6] * steps, [3] * steps],
        inputs=["a", "b"],
        output=["c", "d"],
        packet_digest="test",
        plan="lanes_v13_v11",
    )


def scene():
    row = sample()
    cases = [dict(case=row["case"], lengths=row["lengths"], prefix_hits=row["hits"])]
    records = [
        dict(event="ready", ranks=8, arm="stock", limit=1024, kernel="stock", index="v11"),
        dict(deepcopy(row), phase="warmup"),
        row,
        dict(event="complete", count=1),
    ]
    return records, cases


class BatchTP8(TestCase):
    def test_distinct_ends_clipped_delivery_and_active_rounds(self):
        s = summarize(sample())
        fast, slow = s["lanes"]
        self.assertEqual((fast["rounds"], slow["rounds"]), (171, 341))
        self.assertEqual(fast["tail_ms"], 340)
        self.assertEqual(fast["last_delivery"], 3)
        self.assertEqual(s["tokens"], 2046)
        self.assertAlmostEqual(s["tpot_ms"], (343 + 682) / 2046)
        self.assertAlmostEqual(s["itl_ms"], (343 + 682) / 512)
        self.assertAlmostEqual(s["acceptance"], (171 * 5 + 341 * 2) / (512 * 5))
        self.assertAlmostEqual(s["decode_tps"], 2046000 / 683)
        self.assertAlmostEqual(s["e2e_tps"], 2048000 / 696)
        self.assertAlmostEqual(s["last_delivery_tps"], 2048000 / 692)
        self.assertEqual(s["p95_ms"], 2)
        self.assertEqual(s["ttft_ms"], 9.5)

    def test_32k_acceptance_replays_include_raw_graph_tail(self):
        m = summarize(sample(32768))
        self.assertEqual(m["checked_tokens"], 65536)
        self.assertEqual([len(x) for x in m["accepted_steps"]], [10923, 10923])
        self.assertEqual([x["rounds"] for x in m["lanes"]], [5462, 10923])
        self.assertEqual([x["last_delivery"] for x in m["lanes"]], [1, 1])

    def test_bad_data_rejected(self):
        for field, value in [
            ("inputs", ["a", "a"]),
            ("hits", [6015, 524160]),
            ("eos", [0, 1]),
            ("bad_ranks", 1),
            ("checked", [1023, 1024]),
            ("output", ["c", "other"]),
            ("packet_digest", "mismatch"),
            ("reference_ok", False),
            ("prefill", []),
            ("first", [510, 11]),
            ("rounds", 342),
            ("phase", "warmup"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                records, cases = scene()
                records[2][field] = value
                normalize(records, cases, 1024, "stock")
        for bad in (0, 7, 1, 6):
            with self.subTest(keep=bad), self.assertRaises(ValueError):
                row = sample()
                row["kept"][1] = [bad] * row["rounds"]
                summarize(row)

    def test_raw_predictions_audited_across_arms(self):
        records, cases = scene()
        report = normalize(records, cases, 1024, "stock")
        spec = dict(
            scenario=dict(report, timing="post_first_delivery"),
            offline=dict(profile="batch", cases=cases),
            gates=dict(required=[["mixed", 524288, 2]]),
        )
        validate(spec, "stock", report)
        other = deepcopy(report)
        other["arm"] = "tuned"
        other["results"][0]["packet_digest"] = "unused prediction changed"
        with self.assertRaisesRegex(ValueError, "outputs"):
            evaluate([(report, other)] * 3, {})

    def test_matrix(self):
        paths = sorted((Path(__file__).resolve().parents[1] / "examples").glob("matrix-*.json"))
        observed = set()
        for p in paths:
            spec = json.loads(p.read_text(encoding="utf8"))
            limit = spec["scenario"]["output_tokens"]
            if spec["scenario"]["matrix"] == "long-512":
                timeout = spec["scenario"]["hccl_exec_timeout_s"]
                for task in [spec["baseline"], *spec["candidates"]]:
                    self.assertEqual(task["env"]["HCCL_EXEC_TIMEOUT"], str(timeout))
            cases = shapes(spec)
            if spec["offline"]["profile"] == "batch":
                validate_cases(cases, limit)
                self.assertEqual([spec["baseline"]["name"], spec["candidates"][0]["name"]], list(ARMS))
            for c in cases:
                observed.add((c["case"], max(c["lengths"]), len(c["lengths"]), limit))
                self.assertTrue(all(h / n >= 0.95 for h, n in zip(c["prefix_hits"], c["lengths"])))
        self.assertEqual(
            observed,
            {("repeat", n, b, 1024) for n in LENGTHS for b in (1, 2, 4, 8)}
            | {("mixed", 524288, b, t) for b in (2, 4, 8) for t in (1024, 32768)}
            | {("repeat", 524288, 8, 32768)},
        )
        _, cases = scene()
        for limit in (1023, 100000):
            with self.assertRaises(ValueError):
                validate_cases(cases, limit)
        with self.assertRaises(ValueError):
            validate_cases(cases * 2, 1024)

    def test_summary_keeps_training_and_selection_separate(self):
        from hybridrsi.matrix_report import accuracy
        from hybridrsi.feedback import update_scale

        check = update_scale(
            [dict(actual_ms=ms, conditioned_ms=2, forecast_ms=1.9) for ms in (1.6, 1.8, 2.01)], 1.0
        )
        report = accuracy(check)
        self.assertFalse(report["updated"])
        self.assertAlmostEqual(report["train_only_ms"], 1.7)
        self.assertAlmostEqual(report["selected_error"], abs(2 / 2.01 - 1))
        self.assertGreater(report["train_only_error"], report["selected_error"])
        self.assertAlmostEqual(report["next_forecast_ms"], 1.9)

    def test_audited_lane_and_timeline_metrics(self):
        from hybridrsi.matrix_report import timing, describe_lanes

        data = timing(sample(), False)
        info = describe_lanes([dict(data, pair=1)])
        self.assertEqual(info["n"], 2)
        self.assertEqual(info["worst"], [1, 1])
        self.assertEqual(info["clipped"], 3)
        self.assertAlmostEqual(info["tokens_per_round"], 2046 / 512)
        self.assertAlmostEqual(info["decode_tps"], 2046000 / 683)
        self.assertAlmostEqual(info["tpot_ms"], (343 + 682) / 2046)
        single = dict(
            packets=[[20, 1], [25, 3], [30, 2]],
            speculative_decoding=dict(rounds=[[6144, 2, 3], [6147, 2, 2]]),
            tokens=6,
            tpot_ms=2,
            itl_ms=5,
            length=6144,
            hits=6016,
            elapsed_ms=31,
            itl_p95_ms=5,
        )
        data = timing(single, True)
        info = describe_lanes([dict(data, pair=1)])
        self.assertEqual(info["clipped"], 1)
        self.assertEqual(info["ttft_ms"], 20)
        self.assertAlmostEqual(info["e2e_tps"], 6000 / 31)
