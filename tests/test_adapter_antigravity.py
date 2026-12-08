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

from thin_orch.adapters.antigravity import AntigravityAdapter
from thin_orch.core.state import read_state


class TestAntigravityAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        os.environ["HOME"] = self._tmp.name
        os.environ["THIN_ORCH_HOME"] = str(Path(self._tmp.name) / "thin-orch-data")
        self.adapter = AntigravityAdapter()

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_bounded_inline_gate_and_spill_overwrite_result(self) -> None:
        cid = "conv-agy-1"
        # Call 1 allowed
        r1 = self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "a.py"}}
        )
        self.assertEqual(r1["decision"], "allow")

        # PostToolUse 1: 6000 chars (>2000 tok) triggers overwriteResult spill
        p1 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "Z" * 6000}
        )
        self.assertIn("overwriteResult", p1)
        self.assertIn("spill", p1["overwriteResult"])

        # Call 2 denied-once because inline_tokens > 2000
        r2 = self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "grep_search", "toolInput": {"query": "x"}}
        )
        self.assertEqual(r2["decision"], "deny")

        # UserPromptSubmit resets counters
        self.adapter.handle_payload({"hookEventName": "UserPromptSubmit", "conversationId": cid, "prompt": "next"})
        st = read_state(cid)
        self.assertEqual(st["inline_calls"], 0)
        self.assertEqual(st["inline_tokens"], 0)

    def test_subagent_detection_and_web_isolation(self) -> None:
        # Subagent message with non-finder role still blocked on search_web
        r = self.adapter.handle_payload(
            {
                "hookEventName": "PreToolUse",
                "conversationId": "sub-1",
                "last_user_input": "[Message] sender=parent content=[jev-routed: recon | recon | single n=1] find files",
                "toolName": "search_web",
                "toolInput": {"query": "docs"},
            }
        )
        self.assertEqual(r["decision"], "deny")

        # Finder subagent allowed on search_web
        r_finder = self.adapter.handle_payload(
            {
                "hookEventName": "PreToolUse",
                "conversationId": "sub-finder",
                "last_user_input": "[Message] sender=parent content=[jev-routed: finder | finder | single n=1] search docs",
                "toolName": "search_web",
                "toolInput": {"query": "docs"},
            }
        )
        self.assertEqual(r_finder["decision"], "allow")

    def test_fail_open_on_malformed_json(self) -> None:
        orig_stdin = sys.stdin
        buf = io.StringIO("{not valid json")
        out = io.StringIO()
        try:
            sys.stdin = buf
            with redirect_stdout(out):
                rc = self.adapter.run_stdio()
        finally:
            sys.stdin = orig_stdin
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), {})


if __name__ == "__main__":
    unittest.main()
