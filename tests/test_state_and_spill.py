from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.core.state import read_state, reset_inline_counters, spill_tool_output, update_state
from thin_orch.core.telemetry import emit_event, scrub_secrets, telemetry_path


class TestStateSpillAndTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        os.environ["HOME"] = self._tmp.name
        os.environ["THIN_ORCH_HOME"] = str(Path(self._tmp.name) / "thin-orch-data")

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_state_update_and_reset(self) -> None:
        update_state("sess-1", lambda s: s.update({"inline_calls": 2, "inline_tokens": 1850}))
        st = read_state("sess-1")
        self.assertEqual(st["inline_calls"], 2)
        self.assertEqual(st["inline_tokens"], 1850)

        update_state("sess-1", reset_inline_counters)
        st2 = read_state("sess-1")
        self.assertEqual(st2["inline_calls"], 0)
        self.assertEqual(st2["inline_tokens"], 0)
        self.assertEqual(st2["denied_hashes"], [])

    def test_spill_creates_file_with_1200_char_preview(self) -> None:
        body = "X" * 6500
        res = spill_tool_output("sess-spill", "Bash", body, est_tokens=2720, preview_chars=1200)
        self.assertTrue(res.spill_path.is_file())
        self.assertEqual(res.spill_path.read_text(encoding="utf-8"), body)
        self.assertEqual(len(res.preview_text), 1200)
        self.assertIn(str(res.spill_path), res.notice)
        self.assertIn("5300 chars omitted", res.notice)

    def test_telemetry_secret_scrubbing(self) -> None:
        raw = "token=abcd1234efgh5678ijkl sk-1234567890abcdef123456 ghp_abcdef1234567890abcdef1234"
        scrubbed = scrub_secrets(raw)
        self.assertNotIn("sk-123456", scrubbed)
        self.assertNotIn("ghp_abcdef", scrubbed)
        self.assertNotIn("abcd1234efgh5678ijkl", scrubbed)

        emit_event(
            "pre_tool_use",
            runtime="claude_code",
            session_id="s1",
            data={"detail": raw},
        )
        tpath = telemetry_path()
        self.assertTrue(tpath.is_file())
        rec = json.loads(tpath.read_text(encoding="utf-8").strip())
        self.assertNotIn("sk-123456", rec["detail"])
        self.assertIn("[REDACTED]", rec["detail"])


if __name__ == "__main__":
    unittest.main()
