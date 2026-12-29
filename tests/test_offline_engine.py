"""Opt-in integration. HYBRIDRSI_TEST_ENGINE must name a trusted HybridInfer checkout."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hybridrsi.offline import handoff, read

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    os.environ.get("HYBRIDRSI_TEST_ENGINE"), "set HYBRIDRSI_TEST_ENGINE for CPU + TP8 archive"
)
class EngineIntegration(unittest.TestCase):
    def test_real_frontend_and_readonly_archive(self):
        engine = Path(os.environ["HYBRIDRSI_TEST_ENGINE"]).resolve(strict=True)
        plan = ROOT / "examples/tpot41-cycle.json"

        def call(*args):
            command = [sys.executable, "-B", "-m", "hybridrsi", *map(str, args)]
            return json.loads(subprocess.check_output(command, cwd=ROOT, encoding="utf8", timeout=300))

        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp)
            first = call("cycle", plan, "--waiting", "--history", history, "--engine", engine)
            self.assertFalse(first["promotion"])
            result = first["offline"]
            self.assertEqual(result["queue"], ["optimized"])
            self.assertEqual(sum(c["checked_tokens"] for c in result["cpu"]["cases"]), 3072)
            self.assertGreater(result["cpu"]["restored_ticks"], 0)
            selected, _ = handoff(plan, engine, result["screen"], read(plan), False)
            self.assertEqual([t["name"] for t in selected], ["optimized"])
            report = call("calibrate", plan, "--screen", result["screen"], "--engine", engine, "--archive")
            self.assertEqual(report["kind"], "archive_rehearsal")
            self.assertEqual(set(report["checks"]), {"capacity", "optimized"})
            self.assertTrue(all(len(rows) == 3 for rows in report["checks"].values()))
            self.assertFalse(report["written"] or report["promotion"])
            self.assertFalse(list(history.rglob("calibration.json")))
            self.assertFalse(list(history.rglob("latest.json")))
