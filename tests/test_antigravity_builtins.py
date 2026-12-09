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
from thin_orch.installers.antigravity import AntigravityInstaller
from thin_orch.installers.antigravity_builtins import (
    DEFAULT_KEEP,
    DEFAULT_KNOWN_BUILTINS,
    MANAGED_STUB_MARKER,
    builtin_mute_status,
    discover_builtins,
    mute_builtins,
    unmute_builtins,
)


def _write_skill(root: Path, dir_name: str, content: str) -> Path:
    p = root / dir_name / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


class TestAntigravityBuiltins(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / ".local" / "share" / "thin-orch")
        self.builtin_dir = self.home / ".gemini" / "antigravity" / "builtin" / "skills"
        self.config_dir = self.home / ".gemini" / "config" / "skills"

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _seed_builtins(self) -> None:
        _write_skill(
            self.builtin_dir,
            "antigravity_guide",
            "---\nname: antigravity-guide\ndescription: Guide.\n---\n# Guide\n",
        )
        _write_skill(
            self.builtin_dir,
            "plugin",
            "---\nname: plugin\ndescription: Manage plugins.\n---\n# Plugin\n",
        )
        _write_skill(
            self.builtin_dir,
            "automation",
            "---\nname: automation\ndescription: Automations.\n---\n# Automation\n",
        )
        _write_skill(
            self.builtin_dir,
            "generative_ui",
            "---\nname: generative_ui\ndescription: Render UI.\n---\n# GenUI\n",
        )
        _write_skill(
            self.builtin_dir,
            "migrate-workflows",
            "---\nname: migrate-workflows\ndescription: Migrate.\n---\n# Migrate\n",
        )
        _write_skill(
            self.builtin_dir,
            "swarm_pane",
            "---\nname: swarm_pane\ndescription: Swarm pane.\ndisable-slash-command: true\n---\n# Pane\n",
        )
        _write_skill(
            self.builtin_dir,
            "native_swarm",
            "---\nname: swarm\ndescription: Swarm.\ndisable-model-invocation: true\n---\n# Swarm\n",
        )

    def test_discovery_fallback_when_builtin_dir_missing(self) -> None:
        res = discover_builtins(self.builtin_dir)
        self.assertTrue(res.fallback_used)
        names = tuple(s.skill_name for s in res.skills)
        self.assertEqual(names, DEFAULT_KNOWN_BUILTINS)

    def test_discovery_mismatches_and_already_disabled(self) -> None:
        self._seed_builtins()
        res = discover_builtins(self.builtin_dir)
        self.assertFalse(res.fallback_used)
        by_dir = {s.dir_name: s for s in res.skills}

        self.assertEqual(by_dir["antigravity_guide"].skill_name, "antigravity-guide")
        self.assertEqual(by_dir["antigravity_guide"].stub_dir_name, "antigravity-guide")
        self.assertTrue(by_dir["antigravity_guide"].dir_name_mismatch)

        self.assertTrue(by_dir["native_swarm"].already_disabled)
        self.assertEqual(by_dir["native_swarm"].skill_name, "swarm")

        mismatch_dirs = {m.dir_name: m.skill_name for m in res.mismatches}
        self.assertEqual(mismatch_dirs["antigravity_guide"], "antigravity-guide")
        self.assertEqual(mismatch_dirs["native_swarm"], "swarm")

    def test_mute_keep_slash_handling_and_adopt_empty_stub(self) -> None:
        self._seed_builtins()
        # Pre-existing adoptable empty stub (like migrate-workflows)
        _write_skill(
            self.config_dir,
            "migrate-workflows",
            '---\nname: migrate-workflows\ndescription: ""\ndisable-model-invocation: true\ndisable-slash-command: true\n---\n',
        )
        # Pre-existing real user skill with same name as a builtin must NEVER be clobbered
        user_skill = _write_skill(
            self.config_dir,
            "automation",
            "---\nname: automation\ndescription: My custom automation.\n---\n# Custom instructions\n",
        )

        # Dry run writes nothing new
        dry = mute_builtins(
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
            dry_run=True,
        )
        self.assertTrue(dry.dry_run)
        self.assertFalse((self.config_dir / "antigravity-guide" / "SKILL.md").exists())
        self.assertIn("migrate-workflows", dry.adopted)
        self.assertIn("automation", dry.skipped_user_skills)

        # Apply mute
        res = mute_builtins(
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertEqual(res.keep, DEFAULT_KEEP)
        self.assertIn("antigravity-guide", res.muted)
        self.assertIn("plugin", res.muted)
        self.assertIn("swarm_pane", res.muted)
        self.assertIn("migrate-workflows", res.adopted)
        self.assertIn("generative_ui", res.kept)
        self.assertIn("swarm", res.skipped_already_disabled)
        self.assertIn("automation", res.skipped_user_skills)

        # Kept & already-disabled builtins are NOT stubbed
        self.assertFalse((self.config_dir / "generative_ui").exists())
        self.assertFalse((self.config_dir / "swarm").exists())
        self.assertFalse((self.config_dir / "native_swarm").exists())

        # User skill untouched
        self.assertIn("My custom automation.", user_skill.read_text(encoding="utf-8"))

        # Slash-invokable builtin omits disable-slash-command; legacy/internal keeps it
        plugin_txt = (self.config_dir / "plugin" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("disable-model-invocation: true", plugin_txt)
        self.assertNotIn("disable-slash-command: true", plugin_txt)
        self.assertIn(MANAGED_STUB_MARKER, plugin_txt)

        pane_txt = (self.config_dir / "swarm_pane" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("disable-slash-command: true", pane_txt)
        mig_txt = (self.config_dir / "migrate-workflows" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("disable-slash-command: true", mig_txt)
        self.assertIn(MANAGED_STUB_MARKER, mig_txt)

        # Idempotent second run
        res2 = mute_builtins(
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertEqual(res2.muted, ())
        self.assertEqual(res2.adopted, ())
        self.assertIn("antigravity-guide", res2.unchanged)

    def test_unmute_only_deletes_managed_stubs(self) -> None:
        self._seed_builtins()
        user_custom = _write_skill(
            self.config_dir,
            "my-user-skill",
            "---\nname: my-user-skill\ndescription: Real skill.\n---\n# Keep me\n",
        )
        # Non-empty body with disable-model-invocation: true and <= 8 lines must NOT be adopted or deleted
        user_short = _write_skill(
            self.config_dir,
            "automation",
            '---\nname: automation\ndescription: ""\ndisable-model-invocation: true\n---\nKeep body!\n',
        )
        mute_builtins(
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertTrue((self.config_dir / "plugin" / "SKILL.md").is_file())

        # Dry-run unmute keeps files
        udry = unmute_builtins(config_skills_dir=self.config_dir, dry_run=True)
        self.assertIn("plugin", udry.removed)
        self.assertTrue((self.config_dir / "plugin" / "SKILL.md").is_file())

        # Real unmute deletes managed stubs and preserves user skills
        ures = unmute_builtins(config_skills_dir=self.config_dir)
        self.assertIn("plugin", ures.removed)
        self.assertIn("antigravity-guide", ures.removed)
        self.assertIn("my-user-skill", ures.skipped_unmanaged)
        self.assertIn("automation", ures.skipped_unmanaged)
        self.assertFalse((self.config_dir / "plugin").exists())
        self.assertTrue(user_custom.is_file())
        self.assertTrue(user_short.is_file())

    def test_status_and_cli_and_install_integration(self) -> None:
        self._seed_builtins()
        st0 = builtin_mute_status(
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertEqual(st0.muted, ())
        self.assertIn("plugin", st0.unmuted)

        # CLI mute-builtins with --keep comma-separated + --json
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["mute-builtins", "--keep", "generative_ui,plugin", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("plugin", data["kept"])
        self.assertIn("generative_ui", data["kept"])
        self.assertIn("antigravity-guide", data["muted"])

        # CLI --status --json
        buf_st = io.StringIO()
        with redirect_stdout(buf_st):
            rc_st = main(["mute-builtins", "--status", "--json"])
        self.assertEqual(rc_st, 0)
        st_json = json.loads(buf_st.getvalue())
        self.assertIn("antigravity-guide", st_json["muted"])

        # CLI --skills --unmute
        buf_un = io.StringIO()
        with redirect_stdout(buf_un):
            rc_un = main(["mute-builtins", "--unmute", "--skills", "antigravity-guide", "--json"])
        self.assertEqual(rc_un, 0)
        self.assertEqual(json.loads(buf_un.getvalue())["removed"], ["antigravity-guide"])

        # install --runtime antigravity --mute-builtins --json
        buf_in = io.StringIO()
        with redirect_stdout(buf_in):
            rc_in = main(["install", "--runtime", "antigravity", "--mute-builtins", "--json"])
        self.assertEqual(rc_in, 0)
        in_json = json.loads(buf_in.getvalue())
        self.assertIn("muted_builtins", in_json)
        self.assertIn("plugin", in_json["muted_builtins"]["muted"])

        # AntigravityInstaller.status() reports muted_builtins_count
        inst_st = AntigravityInstaller().status()
        self.assertTrue(inst_st["installed"])
        self.assertGreaterEqual(inst_st["muted_builtins_count"], 1)

    def test_unmute_resolves_dir_name_mismatch(self) -> None:
        self._seed_builtins()
        mute_builtins(
            skills=["antigravity_guide"],
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertTrue((self.config_dir / "antigravity-guide" / "SKILL.md").is_file())

        # Unmuting by dir_name ("antigravity_guide") resolves to stub_dir_name ("antigravity-guide")
        ures = unmute_builtins(
            skills=["antigravity_guide"],
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertEqual(ures.removed, ("antigravity-guide",))
        self.assertEqual(ures.not_found, ())
        self.assertFalse((self.config_dir / "antigravity-guide").exists())

    def test_explicit_skills_without_keep_mutes_default_keep_skill(self) -> None:
        self._seed_builtins()

        # Direct API: skills=["generative_ui"] with keep=None must NOT apply DEFAULT_KEEP
        res = mute_builtins(
            skills=["generative_ui"],
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertEqual(res.keep, ())
        self.assertEqual(res.muted, ("generative_ui",))
        self.assertEqual(res.kept, ())
        self.assertTrue((self.config_dir / "generative_ui" / "SKILL.md").is_file())

        # Clean up and verify via CLI: `thin-orch mute-builtins --skills generative_ui --json`
        unmute_builtins(
            skills=["generative_ui"],
            config_skills_dir=self.config_dir,
            builtin_skills_dir=self.builtin_dir,
        )
        self.assertFalse((self.config_dir / "generative_ui").exists())

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["mute-builtins", "--skills", "generative_ui", "--json"])
        self.assertEqual(rc, 0)
        cli_data = json.loads(buf.getvalue())
        self.assertEqual(cli_data["keep"], [])
        self.assertEqual(cli_data["muted"], ["generative_ui"])
        self.assertEqual(cli_data["kept"], [])
        self.assertTrue((self.config_dir / "generative_ui" / "SKILL.md").is_file())


if __name__ == "__main__":
    unittest.main()
