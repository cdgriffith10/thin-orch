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
from thin_orch.core.config import ThinOrchConfig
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

    def test_warn_mode_emits_at_most_one_nudge_per_user_turn(self) -> None:
        cfg = ThinOrchConfig(mode="warn", max_inline_calls=2, max_inline_tokens=2000, auto_dispatch=False, grill_enabled=False)
        cid = "conv-warn-rate-limit"

        # Turn 1: UserPromptSubmit resets turn state
        self.adapter.handle_payload({"hookEventName": "UserPromptSubmit", "conversationId": cid, "prompt": "check"}, cfg=cfg)

        # Call 1 (under budget) -> no warn nudge
        pre1 = self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "a.py"}},
            cfg=cfg,
        )
        post1 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertNotIn("systemMessage", pre1)
        self.assertNotIn("systemMessage", post1)

        # Call 2 reaches max_inline_calls=2 -> PostToolUse emits the 1 warn nudge for this turn
        pre2 = self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "b.py"}},
            cfg=cfg,
        )
        post2 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertNotIn("systemMessage", pre2)
        self.assertIn("[thin-orch warn]", post2.get("systemMessage", ""))

        # Call 3 (over budget in same turn) -> NO second warn nudge in PreToolUse or PostToolUse
        pre3 = self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "c.py"}},
            cfg=cfg,
        )
        post3 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertEqual(pre3.get("decision"), "allow")
        self.assertNotIn("systemMessage", pre3)
        self.assertNotIn("systemMessage", post3)

        # Subagent dispatch mid-turn resets inline counters, NOT warn_nudged_this_turn
        self.adapter.handle_payload(
            {
                "hookEventName": "PreToolUse",
                "conversationId": cid,
                "toolName": "invoke_subagent",
                "toolInput": {"TypeName": "recon", "Role": "Sweep", "Model": "flash_lite", "Prompt": "scan"},
            },
            cfg=cfg,
        )
        self.assertTrue(read_state(cid)["warn_nudged_this_turn"])

        # Turn 2: PreInvocation / UserPromptSubmit resets warn_nudged_this_turn -> allows 1 nudge again
        self.adapter.handle_payload(
            {"hookEventName": "PreInvocation", "conversationId": cid, "lastUserInput": "next task"},
            cfg=cfg,
        )
        self.assertFalse(read_state(cid)["warn_nudged_this_turn"])

        # Drive over budget in Turn 2 (max_inline_calls=2) -> emits 1 nudge again
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "d.py"}},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "e.py"}},
            cfg=cfg,
        )
        post_t2_2 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertIn("[thin-orch warn]", post_t2_2.get("systemMessage", ""))

    def test_same_prompt_pre_invocation_does_not_reset_warn_nudge(self) -> None:
        cfg = ThinOrchConfig(
            mode="warn",
            max_inline_calls=2,
            max_inline_tokens=2000,
            auto_dispatch=False,
            grill_enabled=False,
        )
        cid = "conv-warn-same-prompt-preinv"

        # Turn 1 starts with PreInvocation (or UserPromptSubmit + PreInvocation)
        self.adapter.handle_payload(
            {"hookEventName": "UserPromptSubmit", "conversationId": cid, "lastUserInput": "check bug"},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PreInvocation", "conversationId": cid, "lastUserInput": "check bug"},
            cfg=cfg,
        )

        # Call 1 (under budget)
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "a.py"}},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )

        # Call 2 reaches budget -> emits [thin-orch warn] once
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "b.py"}},
            cfg=cfg,
        )
        post2 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertIn("[thin-orch warn]", post2.get("systemMessage", ""))
        self.assertTrue(read_state(cid)["warn_nudged_this_turn"])

        # Second PreInvocation in the SAME user turn with the SAME lastUserInput
        self.adapter.handle_payload(
            {"hookEventName": "PreInvocation", "conversationId": cid, "lastUserInput": "check bug"},
            cfg=cfg,
        )
        self.assertTrue(read_state(cid)["warn_nudged_this_turn"])

        # Subsequent over-budget PreToolUse/PostToolUse must NOT emit a second warn nudge
        for path in ("c.py", "d.py", "e.py"):
            pre = self.adapter.handle_payload(
                {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": path}},
                cfg=cfg,
            )
            post = self.adapter.handle_payload(
                {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
                cfg=cfg,
            )
            self.assertEqual(pre.get("decision"), "allow")
            self.assertNotIn("systemMessage", pre)
            self.assertNotIn("systemMessage", post)

        # New user turn: PreInvocation with a NEW lastUserInput resets warn_nudged_this_turn
        self.adapter.handle_payload(
            {"hookEventName": "PreInvocation", "conversationId": cid, "lastUserInput": "now fix the bug"},
            cfg=cfg,
        )
        self.assertFalse(read_state(cid)["warn_nudged_this_turn"])

        # Driving over budget on Turn 2 emits a fresh [thin-orch warn]
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "f.py"}},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.adapter.handle_payload(
            {"hookEventName": "PreToolUse", "conversationId": cid, "toolName": "read_file", "toolInput": {"path": "g.py"}},
            cfg=cfg,
        )
        post_t2 = self.adapter.handle_payload(
            {"hookEventName": "PostToolUse", "conversationId": cid, "toolName": "read_file", "toolOutput": "ok"},
            cfg=cfg,
        )
        self.assertIn("[thin-orch warn]", post_t2.get("systemMessage", ""))


if __name__ == "__main__":
    unittest.main()
