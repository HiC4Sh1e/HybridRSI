"""Exercise clean fast-forward and preservation of local work, without network."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.sync_upstreams import SOURCES, run, sync
from hybridrsi.knowledge import lookup


class SyncTests(unittest.TestCase):
    def test_new_source_invalidates_recent_manifest_once(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            self.assertEqual(SOURCES["DeepInfer"], "https://github.com/deepseek-ai/DeepInfer.git")
            old = {k: v for k, v in SOURCES.items() if k != "DeepInfer"}
            with patch("tools.sync_upstreams.sync", side_effect=lambda r, k, u: {"origin": u}) as sync_one:
                with patch("tools.sync_upstreams.SOURCES", old):
                    self.assertEqual(run(root), 0)
                sync_one.reset_mock()
                self.assertEqual(run(root, due=True), 0)
                self.assertEqual(sync_one.call_count, len(SOURCES))
                self.assertEqual(set(json.loads((root/"sources.json").read_text())["sources"]), set(SOURCES))
                sync_one.reset_mock()
                self.assertEqual(run(root, due=True), 0)
                sync_one.assert_not_called()

    def test_deepinfer_knowledge(self):
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Path(tmp)/"DeepInfer/csrc/engine/scheduler.hpp"
            scheduler.parent.mkdir(parents=True)
            scheduler.write_text("int chunked_prefill = 1;")
            row, = lookup("分块预填", tmp, "DeepInfer")["matches"]
            self.assertEqual(row["path"], "csrc/engine/scheduler.hpp")

    def test_preserve_local_changes(self):
        with tempfile.TemporaryDirectory() as root:
            local, remote = Path(root)/"cache", Path(root)/"remote"
            local.mkdir()
            remote.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=fixture", "-c",
                    "user.email=test@example.org", *args], cwd=remote, text=True)
            git("init", "-q", "-b", "testbranch")
            (remote/"note").write_text("one")
            git("add", "note")
            git("commit", "-qm", "start")
            info = sync(local, "fixture", remote.as_uri())
            self.assertEqual(info["branch"], "testbranch")
            (remote/"note").write_text("two")
            git("commit", "-qam", "update")
            self.assertTrue(sync(local, "fixture", remote.as_uri())["changed"])
            note = local/"fixture"/"note"
            self.assertEqual(note.read_text(), "two")
            note.write_text("mine")
            with self.assertRaisesRegex(ValueError, "local changes"):
                sync(local, "fixture", remote.as_uri())
            self.assertEqual(note.read_text(), "mine")
            with self.assertRaisesRegex(ValueError, "origin"):
                sync(local, "fixture", "https://example.org/other.git")
