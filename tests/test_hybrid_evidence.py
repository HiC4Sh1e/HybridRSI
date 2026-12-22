import json
from pathlib import Path
import tempfile
import unittest

from hybridrsi.diagnosis import counters, device_rows
from hybridrsi.experiment import evaluate, load_metrics, optimize
from hybridrsi.knowledge import lookup


def report(tpot=1.0, **overrides):
    case = dict(case="repeat", length=128, batch_size=2, tokens=32, prefix_hit_rate=.96,
                accuracy=1, passed=True, tpot_ms=tpot, p95_ms=2, output_digest="golden",
                input_digest="prompt", timing_scope="token")
    return dict(model="model", device="cpu", passed=True, accuracy=1,
                results=[{**case, **overrides}])


class EvidenceTests(unittest.TestCase):
    def test_quality_and_workload(self):
        bad = report()
        bad["results"] *= 2
        for value in (bad, report(float("nan")), report(0), report(accuracy=.9),
                      report(tokens=0), report(p95_ms=True), report(output_digest="")):
            with self.assertRaises(ValueError):
                load_metrics(value)
        for variant in (report(output_digest="changed"), report(batch_size=4),
                        report(timing_scope="block"), report(input_digest="other"),
                        report(tokens=64), report(prefix_hit_rate=.98)):
            with self.assertRaises(ValueError):
                evaluate([(report(),variant)]*3, {})
        with self.assertRaises(ValueError):
            evaluate([(report(),report())]*3, {"required":[["repeat",128,8]]})

    def test_interval_and_quality_gates(self):
        with self.assertRaises(ValueError):
            evaluate([(report(),report(.5))]*2,{})
        steady = [(report(),report(.5))]*4
        decision = evaluate(steady, {"min_gain":.4})
        self.assertTrue(decision["accepted"])
        self.assertEqual(decision["cases"][0]["paired_ci95"], [.5,.5])
        noisy = steady[:2]+[(report(),report(1.2))]
        self.assertFalse(evaluate(noisy,{})["accepted"])
        for gate in [{"max_tpot_ms":.3}, {"min_gain":.5},
                     {"max_p95_ms":1.9}, {"min_prefix_hit":.99}]:
            case = evaluate(steady, gate)["cases"][0]
            self.assertEqual(case["rejections"], list(gate))
        self.assertFalse(evaluate([(report(),report(.5,p95_ms=2.4))]*4,{})["accepted"])

    def test_optimizer_retains_evidence_and_checks_resume_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"engine.py").write_text("# v1\n", encoding="utf8")
            planfile = root/"experiment.json"
            def task(name, latency):
                script = "import sys;open(sys.argv[1],'w').write("+repr(json.dumps(report(latency)))+")"
                return {"name":name,"cmd":["{python}","-c",script,"{output}"]}
            plan = {"scenario":{"device":"cpu"}, "pairs":3,
                    "baseline":task("old",1), "candidates":[task("new",.5)]}
            planfile.write_text(json.dumps(plan), encoding="utf8")
            first = optimize(planfile)
            self.assertEqual(first["recommendation"], "new")
            self.assertEqual(len(list(Path(first["evidence"]).glob("trial*.json"))),6)
            second = optimize(planfile,resume=True)
            self.assertEqual(second["baseline"], "new")
            self.assertEqual(second["resumed_from"],first["folder"])
            self.assertEqual(second["recommendation"],"new")
            (root/"engine.py").write_text("# v2\n",encoding="utf8")
            plan["candidates"].append({"name":"bad","cmd":["{python}","-c","exit(1)"]})
            planfile.write_text(json.dumps(plan),encoding="utf8")
            third = optimize(planfile,resume=True)
            self.assertEqual(third["baseline"], "old")
            self.assertIn("reason",third["decisions"][1])
            self.assertTrue((Path(first["evidence"])/"result.json").exists())

    def test_diagnostics(self):
        result = counters({"prefill":{"length":10,"matched":8,"reused":6},
                           "decode":{"batch_size":2,"elapsed_ms":50,"committed":20},
                           "roofline":{"flops":1e8,"peak_tflops":10,
                                       "hbm_bytes":2e6,"hbm_GBps":100},
                           "communication":{"rank_arrivals_us":[1,5,5,2]}})
        self.assertEqual(result["prefill"]["executed_tokens"],4)
        self.assertEqual(result["decode"],{"throughput_tps":400})
        self.assertEqual(result["roofline"]["ideal_lower_bound_us"],20)
        self.assertEqual(result["communication"]["last_ranks"],[1,2])
        with self.assertRaises(ValueError):
            counters({"prefill":{"length":10,"matched":5,"reused":8}})

    def test_only_role_aggregates_in_profile(self):
        row = dict(length="6144",mode="wide",role="MLA",layer="all",stage="total",
                   observations=200,mean_us="10",p95_us="15")
        result = device_rows([row, dict(row,layer="2"),dict(row,stage="index_poll"),
                              dict(row,mode="tp8",role="TP8",mean_us="8")])
        self.assertEqual(len(result["profiles"]),2)
        self.assertEqual(result["profiles"][1]["delta_mean_vs_tp8_us"],2)
        self.assertEqual(len(result["profiles"][1]["signals"]),1)

    def test_local_references_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/"RSInfer/engine/core/change/coordinator.py"
            file.parent.mkdir(parents=True)
            file.write_text("raise ValueError('restart')",encoding="utf8")
            result = lookup("restart",temp,"RSInfer")
            self.assertEqual(result["matches"][0]["line"],1)
            self.assertIn("raise ValueError",result["matches"][0]["excerpt"])
            bundled = lookup("hot", temp, "HybridRSI")
            self.assertTrue(bundled["matches"])
            self.assertFalse(bundled["unavailable"])
