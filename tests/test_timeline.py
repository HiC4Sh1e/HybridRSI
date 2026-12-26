import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi.timeline import report, summarize


def batch(i, rep, arm="base", phase="measure", delay=0):
    origin = 10000 * i
    start = origin + delay
    row = dict(slot=0, length=100, hit=96, tokens=3, errors=0, begin=start+1,
               chunks=[[start+4, 4]], ready=start+4, first=start+6,
               packets=[[start+11, 2]], last=start+11,
               input_digest="fixed", reference_digest="expected", output_digest="expected")
    return dict(event="timeline", serial=i, phase=phase, case="mixed", kind=arm, rep=rep,
                begin=origin, end=start+12, rows=[row])


def sample():
    return [dict(event="timeline_setup", repeats=2),
            batch(1, 0, phase="reference", delay=2000),
            batch(2, 0, phase="warmup", delay=1000),
            batch(3, 1, delay=4), batch(4, 2), batch(5, 1, "page"), batch(6, 2, "page")]


class TimelineTest(unittest.TestCase):
    def test_mean_excludes_warmups_and_does_not_average_absolute_times(self):
        data = summarize(sample())
        self.assertEqual(data["requests"], 6)
        self.assertEqual(len(data["slots"]), 2)
        slot = data["slots"][0]
        self.assertEqual([slot[k] for k in ("wait_ms", "prefill_ms", "join_ms", "ttft_ms",
                                             "decode_ms", "last_ms")], [3, 3, 2, 8, 5, 13])
        a, b = data["matrix"]
        self.assertEqual(a["tpot_ms"], 2.5)
        self.assertEqual(a["p95_ms"], 10)
        self.assertEqual(b["ttft_ms_gain"], .25)
        self.assertEqual(b["min_hit"], .96)

    def test_alignment_by_slot(self):
        trial = batch(1, 1)
        trial["rows"].append(dict(trial["rows"][0], slot=1, length=200, hit=196))
        one = summarize([trial])
        self.assertEqual([s["length"] for s in one["slots"]], [100,200])
        self.assertEqual(one["matrix"][0]["decode_tps"], 800)

    def test_reject_inconsistent_output_length_with_same_digest(self):
        rows = sample()
        event = rows[-1]["rows"][0]
        event.update(tokens=1024, packets=[[event["last"], 1023]])
        with self.assertRaisesRegex(ValueError, "output length"):
            summarize(rows)

    def test_bad_inputs(self):
        for change in (dict(input_digest="new"), dict(reference_digest="new", output_digest="new"),
                       dict(output_digest="unexpected"), dict(errors=1), dict(sequence=12),
                       dict(hit=97, chunks=[[60004, 3]]), dict(first=60001),
                       dict(tokens=5), dict(slot=1), dict(errors=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data = sample()
                data[-1]["rows"][0].update(change)
                summarize(data)
        for change in (dict(rep=1), dict(serial=2), dict(captured=1), dict(plan="other")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data = sample()
                data[-1].update(change)
                summarize(data)
        with self.assertRaises(ValueError):
            summarize(sample()[:-1])
        with self.assertRaises(ValueError):
            summarize(sample() + [dict(event="timeline_complete", trials=7)])
        with self.assertRaises(ValueError):
            summarize(sample(), baseline="missing")

    def test_reports_preserve_failures_and_escape_strings(self):
        events = sample()
        events[-1]["rows"][0].update(output_digest="bad", errors=1)
        events[-2]["local_diff"] = ["L2"]
        events[1]["kind"] = "=name"
        with TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf8") as f:
                for e in events:
                    print(json.dumps(e), file=f)
            title = "</script><script>bad()</script>"
            result = report(path, d, extra=path, title=title)
            self.assertEqual(result["failures"], 2)
            self.assertNotIn(title, (Path(d)/"index.html").read_text(encoding="utf8"))
            self.assertIn("综合时间线", (Path(d)/"report.md").read_text(encoding="utf8"))
            for name, count in [("requests",6),("matrix",2),("mean-timeline",2),
                                ("extra-requests",6)]:
                with (Path(d)/(name+".csv")).open(encoding="utf8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), count)
                if name == "requests":
                    self.assertEqual(rows[0]["arm"], "'=name")
