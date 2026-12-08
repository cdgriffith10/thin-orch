from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.core.estimator import DEFAULT_CHARS_PER_TOKEN, DEFAULT_IMAGE_FLAT_TOKENS, estimate_tokens
from thin_orch.core.models import compute_token_lifetime_cost


class TestEstimatorAndCostMath(unittest.TestCase):
    def test_calibrated_chars_per_token(self) -> None:
        self.assertEqual(DEFAULT_CHARS_PER_TOKEN, 2.39)
        self.assertEqual(DEFAULT_IMAGE_FLAT_TOKENS, 1590)

        est_2k = estimate_tokens("a" * 4780)
        self.assertEqual(est_2k.tokens, 2000)
        self.assertEqual(est_2k.image_count, 0)

        est_1999 = estimate_tokens("a" * 4777)
        self.assertEqual(est_1999.tokens, 1999)

        est_2001 = estimate_tokens("a" * 4783)
        self.assertEqual(est_2001.tokens, 2001)

    def test_png_data_uri_flat_normalization(self) -> None:
        huge_b64 = "A" * 120_000
        payload = f"Screenshot captured: data:image/png;base64,{huge_b64}"
        est = estimate_tokens(payload)
        self.assertEqual(est.image_count, 1)
        # "Screenshot captured: " = 21 chars -> round(21 / 2.39) = 9 tokens + 1590 = 1599
        self.assertEqual(est.tokens, 1590 + round(len("Screenshot captured: ") / 2.39))
        self.assertLess(est.tokens, 2000)

    def test_anthropic_and_openai_image_blocks(self) -> None:
        huge_b64 = "B" * 200_000
        anthropic_payload = [
            {"type": "text", "text": ""},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": huge_b64},
            },
        ]
        est_a = estimate_tokens(anthropic_payload)
        self.assertEqual(est_a.image_count, 1)
        self.assertEqual(est_a.tokens, 1590)

        openai_payload = {
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{huge_b64}"}},
                {"type": "input_image", "image_url": "https://example.com/a.png"},
            ]
        }
        est_o = estimate_tokens(openai_payload)
        self.assertEqual(est_o.image_count, 2)
        self.assertEqual(est_o.tokens, 3180)

    def test_worked_lifetime_cost_opus_and_fable(self) -> None:
        opus = compute_token_lifetime_cost(5000, "Opus-5.5")
        self.assertAlmostEqual(opus.upfront_write_usd, 0.0400, places=4)
        self.assertAlmostEqual(opus.future_reads_and_rewrites_usd, 0.0289, places=4)
        self.assertAlmostEqual(opus.total_usd, 0.0689, delta=0.0005)

        fable = compute_token_lifetime_cost(5000, "Fable-5.2")
        self.assertAlmostEqual(fable.upfront_write_usd, 0.0800, places=4)
        self.assertAlmostEqual(fable.future_reads_and_rewrites_usd, 0.05295, places=4)
        self.assertAlmostEqual(fable.total_usd, 0.1329, delta=0.0005)


if __name__ == "__main__":
    unittest.main()
