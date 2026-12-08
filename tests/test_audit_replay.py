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

from thin_orch.audit.parsers import load_sessions
from thin_orch.audit.replay import InlineRun, SessionTrace, run_audit
from thin_orch.cli import main


class TestAuditAndCounterfactualReplay(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / "thin-orch-data")

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_3_engine_replay_hazard_and_buckets(self) -> None:
        sessions = [
            SessionTrace(
                session_id="s1",
                runtime="claude_code",
                model="Opus-5.5",
                runs=[
                    InlineRun("s1", "claude_code", "Opus-5.5", k=1, tokens=200, is_read_only=True),
                    InlineRun("s1", "claude_code", "Opus-5.5", k=6, tokens=8000, is_read_only=True),
                    InlineRun("s1", "claude_code", "Opus-5.5", k=4, tokens=3500, is_read_only=False),
                ],
                subagent_count=1,
            )
        ]
        summary = run_audit(sessions, max_inline_calls=2, max_inline_tokens=2000)
        self.assertEqual(summary["sessions"], 1)
        self.assertEqual(summary["inline_runs"], 3)
        self.assertEqual(summary["bounded_split"]["kept_inline_runs"], 1)
        self.assertEqual(summary["bounded_split"]["delegated_runs"], 2)

        by_policy = {r["policy"]: r for r in summary["counterfactuals"]}
        self.assertGreater(by_policy["bounded_sonnet"]["saved_pct"], 40.0)
        self.assertGreater(
            by_policy["bounded_tiered"]["saved_pct"],
            by_policy["bounded_sonnet"]["saved_pct"],
        )

        # Hazard curve: k=1 -> 2/3 continue; k=4 -> 1/2 continue
        h_map = {h["k"]: h for h in summary["hazard_curve"]}
        self.assertAlmostEqual(h_map[1]["p_continue"], 2 / 3, places=3)
        self.assertAlmostEqual(h_map[4]["p_continue"], 0.5, places=3)

        # k-buckets sum to 100%
        pct_sum = sum(b["pct_runs"] for b in summary["k_buckets"])
        self.assertAlmostEqual(pct_sum, 100.0, places=1)

    def test_parsers_for_all_4_sources_and_cli(self) -> None:
        # 1. thin-orch telemetry log
        tdir = Path(os.environ["THIN_ORCH_HOME"])
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "telemetry.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"ts": 1.0, "event": "post_tool_use", "runtime": "claude_code", "session_id": "t1", "tool_name": "Read", "est_tokens": 3000, "is_subagent": False}),
                    json.dumps({"ts": 2.0, "event": "user_prompt_submit", "runtime": "claude_code", "session_id": "t1"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 2. Claude Code log
        cdir = self.home / ".claude" / "projects" / "demo"
        cdir.mkdir(parents=True)
        (cdir / "sess1.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"type": "user", "message": {"role": "user", "content": "check foo"}}),
                    json.dumps({"type": "assistant", "message": {"model": "opus-5.5", "usage": {"input_tokens": 1000, "cache_read_input_tokens": 60000}, "content": [{"type": "tool_use", "name": "Read"}]}}),
                    json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "x" * 2390}]}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 3. Antigravity log
        adir = self.home / ".gemini" / "antigravity" / "brain" / "agy-1" / ".system_generated" / "logs"
        adir.mkdir(parents=True)
        (adir / "transcript.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi"}),
                    json.dumps({"source": "MODEL", "type": "PLANNER_RESPONSE", "model": "opus", "input_tokens": 65000, "tool_calls": [{"name": "read_file"}]}),
                    json.dumps({"source": "MODEL", "type": "GENERIC", "content": "y" * 2390}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 4. Codex log
        xdir = self.home / ".codex" / "sessions" / "2026" / "12" / "08"
        xdir.mkdir(parents=True)
        (xdir / "rollout-1.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"type": "session_meta", "payload": {"session_id": "cx-1"}}),
                    json.dumps({"type": "response_item", "payload": {"type": "function_call", "name": "read_file"}}),
                    json.dumps({"type": "response_item", "payload": {"type": "function_call_output", "output": "z" * 2390}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        sessions = load_sessions("auto")
        self.assertEqual(len(sessions), 4)

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            rc = main(["audit", "--source", "auto", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(out_json.getvalue())
        self.assertEqual(parsed["sessions"], 4)
        self.assertEqual(parsed["inline_runs"], 4)

        out_md = io.StringIO()
        with redirect_stdout(out_md):
            rc_md = main(["audit", "--source", "auto", "--markdown"])
        self.assertEqual(rc_md, 0)
        self.assertIn("3-Engine Baseline Cost Breakdown", out_md.getvalue())

        # --runtime claude --since 14d filters stale logs and preserves recent ones
        stale_file = cdir / "stale.jsonl"
        stale_file.write_text(
            json.dumps({"type": "assistant", "message": {"model": "opus-5.5", "content": [{"type": "tool_use", "name": "Read"}]}}) + "\n",
            encoding="utf-8",
        )
        old_ts = os.path.getmtime(stale_file) - (30 * 86400)
        os.utime(stale_file, (old_ts, old_ts))
        out_since = io.StringIO()
        with redirect_stdout(out_since):
            rc_since = main(["audit", "--runtime", "claude", "--since", "14d", "--json"])
        self.assertEqual(rc_since, 0)
        parsed_since = json.loads(out_since.getvalue())
        self.assertEqual(parsed_since["sessions"], 1)


if __name__ == "__main__":
    unittest.main()
