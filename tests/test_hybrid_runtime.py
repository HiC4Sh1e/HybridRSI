from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from hybridrsi import Supervisor, WorkerError
from hybridrsi.scaffold import create_workspace, service_spec, smoke


PROMPT = {"token_ids": [1, 2, 3], "max_new_tokens": 4}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = create_workspace(Path(self.temp.name)/"app")

    def test_bootstrap_only_into_new_directory(self):
        report = smoke(self.root)
        self.assertEqual(len(report["token_ids"]), 1024)
        self.assertEqual(report["restored_hits"], 3)
        self.assertEqual(report["rollback"]["generation"], 3)
        with self.assertRaises(FileExistsError):
            create_workspace(self.root)
        with self.assertRaises(FileNotFoundError):
            create_workspace(self.root.parent/"new", self.root)
        self.assertFalse((self.root.parent/"new").exists())

    def test_source_import_and_standalone_policy(self):
        src = self.root/"hybridinfer"
        src.mkdir()
        (src/"__init__.py").write_text("", encoding="utf8")
        for f in ("adapter.py", "bench.py"):
            (src/f).write_bytes((self.root/f).read_bytes())
        (src/"weights.bin").write_bytes(b"large")
        target = create_workspace(self.root.parent/"boot", self.root)
        manifest = json.loads((target/"source.json").read_text(encoding="utf8"))
        self.assertNotIn("weights.bin", manifest["sha256"])
        self.assertEqual(smoke(target)["original"]["factory"], "hybridinfer.adapter:create")

    def test_failed_policy_candidate_probe_and_import_do_not_swap(self):
        other = create_workspace(self.root.parent/"other")
        broken = other/"adapter.py"
        original = broken.read_text(encoding="utf8")
        (self.root/"bad.py").write_text(
            "def infer(e,r): return {}\ndef selftest(): return False", encoding="utf8")
        (self.root/"hook.py").write_text(
            "def infer(e,r): return {'version':1}\ndef selftest(): return True", encoding="utf8")
        with Supervisor(service_spec(self.root)) as svc:
            pid = svc.status()["pid"]
            tokens = svc.infer(PROMPT)["token_ids"]
            svc.apply("hook.py")
            self.assertEqual(svc.infer(PROMPT), {"version":1})
            for p in ["../hook.py","bad.py"]:
                with self.assertRaises(WorkerError):
                    svc.apply(p)
                self.assertEqual(svc.infer(PROMPT), {"version":1})
            svc.undo()
            with self.assertRaisesRegex(WorkerError, "probe mismatch"):
                svc.restart(probe={"request": PROMPT, "expected": {}})
            broken.write_text(original.replace('state["schema"] != 1',
                                               'state["schema"] != 2'), encoding="utf8")
            with self.assertRaisesRegex(WorkerError, "incompatible"):
                svc.restart(service_spec(other))
            broken.write_text("raise ValueError('startup failed')", encoding="utf8")
            with self.assertRaisesRegex(WorkerError, "startup failed"):
                svc.restart(service_spec(other))
            self.assertEqual(svc.status()["pid"], pid)
            self.assertEqual(svc.infer(PROMPT)["token_ids"], tokens)
            with self.assertRaises(WorkerError):
                svc.rollback()

    def test_old_worker_serves_during_prepare_and_transfers_last_request(self):
        root = create_workspace(self.root.parent/"staging")
        with (root/"adapter.py").open("a", encoding="utf8") as f:
            f.write("\nfrom pathlib import Path\nimport time\nPath('ready').touch()\n"
                    "while not Path('proceed').exists(): time.sleep(.01)\n")
        with Supervisor(service_spec(self.root), timeout=15) as svc, ThreadPoolExecutor(1) as pool:
            swap = pool.submit(svc.restart, service_spec(root))
            try:
                deadline = time.monotonic()+5
                while not (root/"ready").exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue((root/"ready").exists())
                self.assertEqual(svc.infer(PROMPT)["prefix_hits"], 0)
            finally:
                (root/"proceed").touch()
            self.assertEqual(swap.result(timeout=10)["generation"], 2)
            self.assertEqual(svc.infer(PROMPT)["prefix_hits"], 3)
            second = {"token_ids":[5,3]}
            svc.infer(second)
            svc.rollback()
            self.assertEqual(svc.infer(second)["prefix_hits"], 2)

    def test_jsonl_errors_do_not_end_service(self):
        cmds = [{"op":"unsupported"}, {"op":"infer","request":PROMPT},
                {"op":"restart","keep_previous":False}, {"op":"exit"}]
        result = subprocess.run([sys.executable,"-m","hybridrsi","serve","--root",str(self.root)],
                                input="\n".join(map(json.dumps,cmds)), capture_output=True,
                                text=True, encoding="utf8", check=True, timeout=30)
        records = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual([r["ok"] for r in records], [True,False,True,True])
        self.assertFalse(records[-1]["value"]["rollback_available"])
