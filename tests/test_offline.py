"""In-memory timing fixtures exercise gates and local versioning. No device is invoked."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hybridrsi.campaign import plan
from hybridrsi.experiment import optimize
from hybridrsi.feedback import calibrate, update_scale, validate
from hybridrsi.offline import read, screen, shapes


def predict(engine, jobs, frontend=None):
    outputs = []
    for job in jobs:
        ms = job.get("factors", {}).get("target", 1.0)
        outputs.append(
            dict(
                tpot_ms=ms,
                itl_ms=ms * 1023 / 171,
                decode_tps=1000 / ms,
                notes=[],
                rounds=171,
                acceptance=1.0,
            )
        )
    return {"cpu": {"passed": True}, "estimates": outputs}


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = root = Path(tmp.name)
        self.history = root / "history"
        self.path = root / "plan.json"
        package = root / "hybridinfer/backends/cpu"
        package.mkdir(parents=True)
        (package / "calibration.json").write_text("{}")
        self.engine_file = package / "simulate.py"
        self.engine_file.write_text("# test")
        self.runner = root / "runner.py"
        self.runner.write_text("raise RuntimeError('not for execution')")

        def task(name, ratio):
            return dict(
                name=name,
                simulation={"factors": {"target": ratio}},
                cmd=["{python}", "runner.py", name],
                sources=["runner.py"],
            )

        self.spec = dict(
            scenario=dict(
                model="DeepSeek-V4.1-Flash-1017",
                device="Ascend950DT",
                topology="TP8",
                dtype="bf16",
                timing="post_first_delivery",
                revision="test",
                output_tokens=1024,
            ),
            pairs=3,
            aa_pairs=3,
            offline=dict(profile="four", cases=[dict(case="repeat", lengths=[6144])]),
            gates=dict(required=[["repeat", 6144, 1]], min_prefix_hit=0.95, min_gain=0.01),
            baseline=task("base", 1),
            candidates=[task("slow", 1.2), task("tiny", 0.99), task("fast", 0.8)],
        )
        self.save()
        self.mock = patch("hybridrsi.offline.run_engine", side_effect=predict).start()
        self.fit_mock = patch("hybridrsi.feedback.run_engine", side_effect=predict).start()
        self.addCleanup(patch.stopall)
        self.trials = []

    def save(self):
        self.path.write_text(json.dumps(self.spec))

    def waiting(self):
        review = plan(self.spec, base=self.base, upstream=self.base, waiting=True, history=self.history)
        return screen(self.path, self.base, self.history, review)

    def sample(self, name):
        ms = {"base": 1.1, "fast": 0.84, "tiny": 1.08}[name]
        return dict(
            kind="npu_measurement",
            arm=name,
            build_id="mock" + name,
            passed=True,
            accuracy=1,
            reps=1,
            warmup=1,
            **self.spec["scenario"],
            results=[
                dict(
                    case="repeat",
                    length=6144,
                    batch_size=1,
                    input_lengths=[6144],
                    input_digest="constant",
                    output_digest="equal",
                    prefix_hits=[6016],
                    prefix_hit_rate=6016 / 6144,
                    output_tokens=1024,
                    checked_tokens=1024,
                    tokens=1023,
                    accepted_steps=[[5] * 171],
                    accuracy=1,
                    passed=True,
                    tpot_ms=ms,
                    itl_ms=ms * 1023 / 171,
                    p95_ms=1,
                    timing_scope="post_first_delivery",
                )
            ],
        )

    def fake(self, task, base, target, timeout):
        self.trials.append(task["name"])
        result = self.sample(task["name"])
        result["trial_id"] = task["env"]["HYBRIDRSI_TRIAL"]
        target.write_text(json.dumps(result))
        return result

    def run_test_plan(self, file, **kw):
        with patch("hybridrsi.experiment._run", side_effect=self.fake):
            return optimize(self.path, self.history, engine=self.base, screen=file, device_ready=True, **kw)

    def test_screen_does_not_execute_and_handoff_is_explicit(self):
        with patch("hybridrsi.experiment._run") as runner:
            review = self.waiting()
            self.assertEqual(review["queue"], ["fast"])
            self.assertEqual(
                [x["status"] for x in review["ranking"]], ["priority", "uncertain", "regression"]
            )
            self.assertFalse(review["promotion"])
            with self.assertRaises(ValueError):
                optimize(self.path)
            with self.assertRaises(ValueError):
                optimize(self.path, screen=review["screen"], engine=self.base)
            with self.assertRaises(ValueError):
                optimize(
                    self.path, screen=review["screen"], engine=self.base, device_ready=True, resume=True
                )
            runner.assert_not_called()
        self.assertFalse(list(self.history.rglob("latest.json")))
        self.assertFalse(list(self.history.rglob("calibration.json")))

    def test_paired_learning_then_reuse_and_no_double_count(self):
        file = self.waiting()["screen"]
        result = self.run_test_plan(file)
        self.assertEqual(result["recommendation"], "fast")
        self.assertEqual(self.trials, ["base"] * 6 + ["fast", "base", "base", "fast", "fast", "base"])
        self.assertEqual(result["calibration"]["updated"], 2)
        receipt = read(result["calibration"]["feedback"])
        self.assertEqual(receipt["checks"]["base"][0]["train"], 2)
        self.assertTrue(calibrate(self.path, self.base, file, result["evidence"])["duplicate"])
        with self.assertRaisesRegex(ValueError, "screen again"):
            self.run_test_plan(file)
        after = read(self.waiting()["screen"])
        self.assertEqual(after["calibration"], result["calibration"]["version"])
        self.assertAlmostEqual(after["estimates"]["fast"][0]["tpot_ms"], 0.84)
        self.assertAlmostEqual(after["estimates"]["base"][0]["tpot_ms"], 1.1)
        self.spec["candidates"][-1]["simulation"]["factors"]["target"] = 0.7
        self.save()
        later = read(self.waiting()["screen"])
        self.assertEqual(later["estimates"]["fast"][0]["scale"], 1.0)
        self.assertAlmostEqual(later["estimates"]["base"][0]["scale"], 1.1)
        self.spec["candidates"][-1]["simulation"]["factors"]["target"] = 0.8
        self.save()
        trial = Path(result["evidence"]) / "trial-0-4-0.json"
        row = read(trial)
        row["results"][0]["p95_ms"] = 0.7
        trial.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "changed after evaluation"):
            calibrate(self.path, self.base, file, result["evidence"])

    def test_drift_rejected_before_execution(self):
        file = Path(self.waiting()["screen"])
        self.engine_file.write_text("# changed")
        with self.assertRaises(ValueError):
            self.run_test_plan(file)
        file = Path(self.waiting()["screen"])
        self.runner.write_text("# modified runner")
        with self.assertRaises(ValueError):
            self.run_test_plan(file)
        file = Path(self.waiting()["screen"])
        data = read(file)
        data["queue"].append("slow")
        file.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.run_test_plan(file)
        self.assertFalse(self.trials)

    def test_bad_inputs_before_cpu(self):
        for changed in (dict(prefix_hits=[0]), dict(lengths=[6144, 6144]), dict(hardware="npu")):
            self.spec["offline"]["cases"] = [dict(dict(case="repeat", lengths=[6144]), **changed)]
            with self.assertRaises(ValueError):
                shapes(self.spec)
        self.spec["scenario"]["output_tokens"] = 64
        with self.assertRaises(ValueError):
            shapes(self.spec)
        self.mock.assert_not_called()

    def test_long_mixed_acceptance_and_slow_lane(self):
        self.spec["scenario"]["output_tokens"] = 32768
        self.spec["offline"] = dict(profile="batch", cases=[dict(case="mixed", lengths=[6144, 524288])])
        self.spec["gates"]["required"] = [["mixed", 524288, 2]]
        report = self.sample("base")
        row = report["results"][0]
        # The faster lane stops after 5462 packets, the fixed graph still runs 10923.
        row.update(
            case="mixed",
            batch_size=2,
            length=524288,
            input_lengths=[6144, 524288],
            output_tokens=32768,
            checked_tokens=65536,
            tokens=65534,
            prefix_hits=[6016, 524160],
            prefix_hit_rate=1 - 256 / (6144 + 524288),
            accepted_steps=[[5] * 10923, [2] * 10923],
            itl_ms=8.0,
            tpot_ms=8.0 * (5462 + 10923) / 65534,
        )
        self.assertEqual(validate(self.spec, "base", report), [row])
        row["prefix_hits"].reverse()
        with self.assertRaises(ValueError):
            validate(self.spec, "base", report)
        row["prefix_hits"].reverse()
        row["itl_ms"] = row["tpot_ms"] * 65534 / (2 * 10923)
        with self.assertRaises(ValueError):
            validate(self.spec, "base", report)

    def test_bad_measurement_does_not_update(self):
        for update in (dict(kind="simulation"), dict(trial_id="old"), dict(device="cpu"), dict(warmup=0)):
            report = self.sample("fast")
            report["trial_id"] = "case/r"
            report.update(update)
            with self.assertRaises(ValueError):
                validate(self.spec, "fast", report, Path("case/r.json"))
        for update in (
            dict(timing_scope="other"),
            dict(accepted_steps=[[5] * 170]),
            dict(itl_ms=1),
            dict(output_tokens=8),
            dict(prefix_hits=[1]),
        ):
            report = self.sample("fast")
            report["results"][0].update(update)
            with self.assertRaises(ValueError):
                validate(self.spec, "fast", report)
        file = self.waiting()["screen"]
        sample = self.sample

        def mismatch(arm):
            result = sample(arm)
            if arm == "fast":
                result["results"][0]["accepted_steps"][0][-1] = 2
            return result

        self.sample = mismatch
        report = self.run_test_plan(file)
        self.assertIn("acceptance", report["decisions"][0]["reason"])
        self.assertNotIn("calibration", report)
        self.assertFalse(list(self.history.rglob("calibration.json")))

    def test_reject_worse_holdout_and_big_jumps(self):
        for ratios in ([1.4, 1.2, 0.97], [3, 3, 3]):
            rows = [dict(actual_ms=x, conditioned_ms=1.0) for x in ratios]
            self.assertEqual(update_scale(rows, 1.0)["scale"], 1.0)

    def test_multiple_rounds_and_changed_build(self):
        first = self.run_test_plan(self.waiting()["screen"])
        second = self.run_test_plan(self.waiting()["screen"])
        self.assertNotEqual(first["calibration"]["version"], second["calibration"]["version"])
        self.assertEqual(second["calibration"]["updated"], 0)
        self.assertEqual([d["name"] for d in second["decisions"]], ["fast"])
        latest = self.waiting()
        changes = {r["name"]: r for r in latest["ranking"]}
        self.assertEqual(changes["tiny"]["gain_source"], "raw_simulation")
        self.assertAlmostEqual(changes["tiny"]["worst_case_gain"], 0.01)
        self.assertEqual(changes["fast"]["gain_source"], "paired_calibration")
        original = self.sample
        self.sample = lambda arm: dict(original(arm), build_id="different")
        bad = self.run_test_plan(self.waiting()["screen"])
        self.assertIn("build", bad["decisions"][0]["reason"])
        self.assertNotIn("calibration", bad)
        self.assertEqual(bad["recommendation"], "base")

    def test_uncertain_is_explicit_and_poor_gains_cannot_win(self):
        first = self.waiting()["screen"]
        result = self.run_test_plan(first, include_uncertain=True)
        self.assertEqual([d["name"] for d in result["decisions"]], ["fast", "tiny"])
        self.assertNotIn("slow", self.trials)
        self.assertEqual(result["recommendation"], "fast")

    def test_incomplete_or_mismatched_sources(self):
        self.spec["candidates"][0]["sources"] = ["missing.py"]
        self.save()
        with self.assertRaisesRegex(ValueError, "sources"):
            self.waiting()
        self.mock.assert_not_called()

    def test_failed_cpu_blocks_screen(self):
        self.mock.side_effect = RuntimeError("mismatched tokens")
        with self.assertRaises(RuntimeError):
            self.waiting()
        self.assertFalse(list(self.history.rglob("*.json")))
