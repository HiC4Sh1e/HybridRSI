"""Exercise clean fast-forward and preservation of local work, without network."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.sync_upstreams import sync


class SyncTests(unittest.TestCase):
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
