from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.cli import main


class TestInstallersIsolatedHome(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / ".local" / "share" / "thin-orch")

        # Seed existing user configs and user hooks that must NEVER be lost.
        (self.home / ".claude" / "agents").mkdir(parents=True)
        (self.home / ".claude" / "settings.json").write_text(
            json.dumps(
                {
                    "model": "opus",
                    "hooks": {
                        "PreToolUse": [
                            {
                                "matcher": "Bash",
                                "hooks": [{"type": "command", "command": "python3 user_hook.py"}],
                            }
                        ]
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (self.home / ".claude" / "CLAUDE.md").write_text("# User Rules\nKeep my rules.\n", encoding="utf-8")
        (self.home / ".claude" / "agents" / "custom.md").write_text("user custom agent\n", encoding="utf-8")

        (self.home / ".codex").mkdir(parents=True)
        (self.home / ".codex" / "hooks.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "PreToolUse": [
                            {
                                "matcher": "*",
                                "hooks": [{"type": "command", "command": "python3 user_codex.py"}],
                            }
                        ]
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (self.home / ".codex" / "AGENTS.md").write_text("# User Codex Rules\n", encoding="utf-8")

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_idempotent_install_backups_and_clean_uninstall(self) -> None:
        # 1. Dry-run makes no changes to Antigravity plugin dir
        self.assertEqual(main(["install", "--dry-run"]), 0)
        self.assertFalse((self.home / ".gemini" / "config" / "plugins" / "thin-orch").exists())

        # 2. First install writes files & creates timestamped backups for modified existing files
        self.assertEqual(main(["install"]), 0)
        self.assertTrue((self.home / ".gemini" / "config" / "plugins" / "thin-orch" / "hooks.json").is_file())
        self.assertTrue((self.home / ".claude" / "agents" / "recon.md").is_file())
        self.assertTrue((self.home / ".codex" / "agents" / "finder.toml").is_file())

        claude_baks = list((self.home / ".claude").glob("settings.json.bak-*"))
        self.assertGreaterEqual(len(claude_baks), 1)
        codex_baks = list((self.home / ".codex").glob("hooks.json.bak-*"))
        self.assertGreaterEqual(len(codex_baks), 1)

        # User hooks and content preserved
        cc_settings = json.loads((self.home / ".claude" / "settings.json").read_text(encoding="utf-8"))
        cmds = [
            h["command"]
            for grp in cc_settings["hooks"]["PreToolUse"]
            for h in grp["hooks"]
        ]
        self.assertIn("python3 user_hook.py", cmds)
        self.assertTrue(any("thin-orch hook --runtime claude_code" in c for c in cmds))
        self.assertIn("Stop", cc_settings["hooks"])
        self.assertIn("# User Rules", (self.home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8"))

        # 3. Second install is strictly idempotent (no new backups, 0 changed files)
        baks_before = len(list((self.home / ".claude").glob("settings.json.bak-*")))
        self.assertEqual(main(["install"]), 0)
        baks_after = len(list((self.home / ".claude").glob("settings.json.bak-*")))
        self.assertEqual(baks_before, baks_after)

        # 4. Doctor passes (overall and per-runtime alias)
        self.assertEqual(main(["doctor"]), 0)
        self.assertEqual(main(["doctor", "--runtime", "claude"]), 0)
        self.assertEqual(main(["doctor", "--runtime", "codex"]), 0)

        # 4b. CLI aliases --runtime claude --mode enforce --with-starter-agents --yes work
        self.assertEqual(
            main(["install", "--runtime", "claude", "--mode", "enforce", "--yes"]),
            0,
        )
        self.assertEqual(
            main(["install", "--runtime", "codex", "--mode", "enforce", "--with-starter-agents", "--yes"]),
            0,
        )

        # 5. Uninstall removes ONLY thin-orch entries and preserves all user data
        self.assertEqual(main(["uninstall"]), 0)
        self.assertFalse((self.home / ".gemini" / "config" / "plugins" / "thin-orch").exists())
        self.assertFalse((self.home / ".claude" / "agents" / "recon.md").exists())
        self.assertTrue((self.home / ".claude" / "agents" / "custom.md").is_file())
        self.assertFalse((self.home / ".codex" / "agents" / "finder.toml").exists())

        cc_after = json.loads((self.home / ".claude" / "settings.json").read_text(encoding="utf-8"))
        cmds_after = [
            h["command"]
            for grp in cc_after["hooks"]["PreToolUse"]
            for h in grp["hooks"]
        ]
        self.assertEqual(cmds_after, ["python3 user_hook.py"])
        claude_md_after = (self.home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8")
        self.assertIn("# User Rules", claude_md_after)
        self.assertNotIn("thin-orch:begin", claude_md_after)

        codex_after = json.loads((self.home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
        codex_cmds = [
            h["command"]
            for grp in codex_after["hooks"]["PreToolUse"]
            for h in grp["hooks"]
        ]
        self.assertEqual(codex_cmds, ["python3 user_codex.py"])


if __name__ == "__main__":
    unittest.main()
