import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hybridrsi.cli import _parser
from hybridrsi.ds41 import command, run, summarize


def events():
    yield dict(event="loaded", backend="direct")
    yield dict(event="prefix", backend="direct", length=6144, full_input="input")
    for mode in ("greedy", "dspark", "greedy_graph", "dspark_graph"):
        spec = mode.startswith("dspark")
        graph = mode.endswith("_graph")
        for rep in range(2):
            rounds = [[7168+i, 0, 1] for i in range(63)]
            counters = {"target": dict(captures=0, eager=0, replays=64),
                        "draft": dict(captures=0, eager=0, replays=63 if spec else 0)}
            totals = {k: dict(captures=int(bool(v["replays"])), eager=0, replays=(rep+1)*v["replays"])
                      for k,v in counters.items()}
            yield dict(event="request", backend="direct", length=6144, mode=mode,
                       graph=totals if graph else {},
                       phase="measure" if rep else "warmup", rep=rep, hits=6016, ok=True,
                       output_digest="tokens", tpot_ms=1., graph_delta=counters if graph else {},
                       packets=[[i+1, 1] for i in range(64)],
                       speculative_decoding=dict(rounds=rounds, draft_tokens=315, accepted_tokens=0,
                                                 committed_drafts=0, corrections=63) if spec else None)
    yield dict(event="completed", backend="direct")


class Matrix(TestCase):
    def test_selected_flags_and_device_error(self):
        for flags, extra in (([], []), (["--graph"], ["greedy_graph"]), (["--speculative"], ["dspark"])):
            args = _parser().parse_args(["ds41", "--model-dir", "model", "--tpot41", "src",
                                         "--output", "log", *flags])
            self.assertEqual(command(args)[1], ["greedy"] + extra)
            with patch("hybridrsi.ds41.importlib.util.find_spec", return_value=None), \
                    self.assertRaisesRegex(RuntimeError, "torch_npu"):
                run(args)

    def test_controlled_trace_and_offline_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"run.jsonl"
            args = _parser().parse_args(["ds41", "--verify", "--graph", "--speculative", "--output",
                                         str(path), "--check-rollback", "--repeats", "1"])
            rows = list(events())
            cursor, rounds = 7168, []
            for k in list(range(6))*3:
                rounds.append([cursor, k, k+1])
                cursor += k+1
            rows.insert(-1, dict(event="controlled_rejections", backend="direct", length=6144,
                                 output_digest="tokens", rounds=rounds))
            for valid in (True, False):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
                if valid:
                    self.assertEqual(run(args)["scope"], "offline")
                else:
                    with self.assertRaisesRegex(ValueError, "rejection"):
                        run(args)
                rounds[-1][2] = 4

    def test_dry_run(self):
        args = _parser().parse_args(["ds41", "--model-dir", "model", "--tpot41", "src",
                                     "--output", "log", "--graph", "--speculative", "--dry-run"])
        argv, modes = command(args)
        self.assertIn("--nproc-per-node=8", argv)
        self.assertEqual(modes, ["greedy", "dspark", "greedy_graph", "dspark_graph"])
        self.assertIn("--graphs", argv)
        self.assertIn("--dspark", argv)

    def test_measure_only_and_missing_or_false_evidence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"run.jsonl"
            def check(rows):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
                return summarize(path, [6144], ["greedy", "dspark", "greedy_graph", "dspark_graph"], 1)

            rows = list(events())
            result = check(rows)
            self.assertEqual(len(result), 4)
            self.assertEqual(result[-1]["draft_tokens"], 315)
            for bad in (rows[:-1], rows[:3]+rows[4:], rows[:5]+[rows[4]]+rows[5:]):
                with self.assertRaises(ValueError):
                    check(bad)
            for change in ("counter", "mode", "cursor", "digest", "accept", "eager", "packet", "stale"):
                rows = list(events())
                r = rows[-2]
                if change == "stale":
                    r["graph"] = rows[-3]["graph"]
                elif change == "counter":
                    r["graph_delta"]["draft"]["replays"] = 0
                elif change == "mode":
                    r["speculative_decoding"] = None
                elif change == "cursor":
                    r["speculative_decoding"]["rounds"][1][0] -= 1
                elif change == "digest":
                    r["output_digest"] = "different"
                elif change == "accept":
                    r["speculative_decoding"]["accepted_tokens"] = 1
                elif change == "eager":
                    r["graph_delta"]["target"]["eager"] = 1
                else:
                    r["packets"][-1][1] = 2
                with self.subTest(change=change), self.assertRaises(ValueError):
                    check(rows)
