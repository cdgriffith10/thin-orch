from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.cli import main
from thin_orch.installers.claude_code import ClaudeCodeInstaller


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
        self.assertEqual(list((self.home / ".claude" / "agents").glob("*.md.bak-*")), [])

    def test_claude_dry_run_idempotent_status_runtime_and_bak_cleanup(self) -> None:
        # Pre-existing user recon.md that will be overwritten with --force and backed up
        user_recon = self.home / ".claude" / "agents" / "recon.md"
        user_recon.write_text("# User custom recon\n", encoding="utf-8")

        # dry_run before install reports pending changes without writing
        pre_dry = ClaudeCodeInstaller().install(dry_run=True)
        self.assertGreater(len(pre_dry["changed"]), 0)
        self.assertIn(str(self.home / ".claude" / "CLAUDE.md"), pre_dry["changed"])
        self.assertNotIn("thin-orch:begin", (self.home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8"))

        # Install with --force -> creates recon.md.bak-* for user's original recon.md
        self.assertEqual(main(["install", "--runtime", "claude", "--force"]), 0)
        recon_baks = list((self.home / ".claude" / "agents").glob("recon.md.bak-*"))
        self.assertEqual(len(recon_baks), 1)
        # Seed a stale managed backup too (simulating an earlier upgrade/uninstall)
        stale_bak = self.home / ".claude" / "agents" / "builder.md.bak-20260101-000000"
        stale_bak.write_text("# old\n\n<!-- thin-orch:managed -->\n", encoding="utf-8")

        # Idempotent dry-run after install reports 0 changes
        post_dry = ClaudeCodeInstaller().install(dry_run=True)
        self.assertEqual(post_dry["changed"], [])
        dry_buf = io.StringIO()
        with redirect_stdout(dry_buf):
            self.assertEqual(main(["install", "--runtime", "claude", "--dry-run"]), 0)
        self.assertIn("0 would change", dry_buf.getvalue())

        # `thin-orch status --runtime claude --json` filters strictly to claude_code
        st_buf = io.StringIO()
        with redirect_stdout(st_buf):
            self.assertEqual(main(["status", "--runtime", "claude", "--json"]), 0)
        st_json = json.loads(st_buf.getvalue())
        self.assertEqual([rt["runtime"] for rt in st_json["runtimes"]], ["claude_code"])
        self.assertTrue(st_json["runtimes"][0]["installed"])

        # Text `status --runtime claude` works as well
        txt_buf = io.StringIO()
        with redirect_stdout(txt_buf):
            self.assertEqual(main(["status", "--runtime", "claude"]), 0)
        self.assertIn("claude_code: installed", txt_buf.getvalue())
        self.assertNotIn("codex:", txt_buf.getvalue())

        # Uninstall restores user's original recon.md, removes managed agents, and leaves zero .md.bak-* clutter
        self.assertEqual(main(["uninstall", "--runtime", "claude"]), 0)
        self.assertTrue(user_recon.is_file())
        self.assertEqual(user_recon.read_text(encoding="utf-8"), "# User custom recon\n")
        self.assertFalse((self.home / ".claude" / "agents" / "builder.md").exists())
        self.assertTrue((self.home / ".claude" / "agents" / "custom.md").is_file())
        self.assertEqual(list((self.home / ".claude" / "agents").glob("*.md.bak-*")), [])

    def test_uninstall_preserves_unrelated_and_customized_files_and_sorts_collisions(self) -> None:
        from thin_orch.installers.claude_code import _sentinel_block_needs_update
        from thin_orch.installers.common import SENTINEL_BEGIN, SENTINEL_END

        agents_dir = self.home / ".claude" / "agents"
        custom_bak = agents_dir / "custom.md.bak-20250101-120000"
        custom_bak.write_text("user custom backup\n", encoding="utf-8")
        manual_bak = agents_dir / "recon.md.bak-manual"
        manual_bak.write_text("manual recon backup\n", encoding="utf-8")

        # Install Claude Code
        self.assertEqual(main(["install", "--runtime", "claude"]), 0)

        # Seed same-second numeric collision backups for builder.md (-2 vs -10)
        (agents_dir / "builder.md.bak-20260101-120000-2").write_text("older v2\n", encoding="utf-8")
        (agents_dir / "builder.md.bak-20260101-120000-10").write_text("newest v10\n", encoding="utf-8")

        # User edits recon.md after install without removing MANAGED_MD_MARKER
        recon_path = agents_dir / "recon.md"
        edited_recon = recon_path.read_text(encoding="utf-8") + "\n# User post-install customization\n"
        recon_path.write_text(edited_recon, encoding="utf-8")
        recon_user_bak = agents_dir / "recon.md.bak-20260101-120000"
        recon_user_bak.write_text("pre-install recon\n", encoding="utf-8")
        recon_managed_bak = agents_dir / "recon.md.bak-20260101-120001"
        recon_managed_bak.write_text("old template\n\n<!-- thin-orch:managed -->\n", encoding="utf-8")

        res = ClaudeCodeInstaller().uninstall()
        self.assertTrue(custom_bak.is_file())
        self.assertTrue(manual_bak.is_file())
        self.assertTrue(recon_path.is_file())
        self.assertEqual(recon_path.read_text(encoding="utf-8"), edited_recon)
        self.assertTrue(recon_user_bak.is_file())
        self.assertFalse(recon_managed_bak.exists())
        self.assertTrue(any("recon.md" in n for n in res["notes"]))

        # builder.md restores -10 (not -2) and removes its timestamped backups
        self.assertEqual((agents_dir / "builder.md").read_text(encoding="utf-8"), "newest v10\n")
        self.assertFalse((agents_dir / "builder.md.bak-20260101-120000-2").exists())
        self.assertFalse((agents_dir / "builder.md.bak-20260101-120000-10").exists())

        # uninstall --dry-run on CLAUDE.md without sentinel does not claim sentinel removal
        claude_md = self.home / ".claude" / "CLAUDE.md"
        claude_md.write_text("# Pure user rules\n", encoding="utf-8")
        dry_res = ClaudeCodeInstaller().uninstall(dry_run=True)
        self.assertNotIn(f"{claude_md}#sentinel", dry_res["removed"])

        # Reversed sentinels in CLAUDE.md do not raise ValueError in _sentinel_block_needs_update
        claude_md.write_text(f"{SENTINEL_END}\n{SENTINEL_BEGIN}\n", encoding="utf-8")
        self.assertTrue(_sentinel_block_needs_update(claude_md, "rules"))

    def test_status_deduplicates_alias_and_repeated_runtimes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(
                main(["status", "--runtime", "claude", "--runtime", "claude_code", "--runtime", "claude", "--json"]),
                0,
            )
        data = json.loads(buf.getvalue())
        self.assertEqual([rt["runtime"] for rt in data["runtimes"]], ["claude_code"])

        txt_buf = io.StringIO()
        with redirect_stdout(txt_buf):
            self.assertEqual(
                main(["status", "--runtime", "claude", "--runtime", "claude_code"]),
                0,
            )
        self.assertEqual(txt_buf.getvalue().count("claude_code:"), 1)


if __name__ == "__main__":
    unittest.main()
