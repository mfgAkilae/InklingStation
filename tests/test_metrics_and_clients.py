"""Tests for llama-server b12905 Prometheus /metrics parsing and OpenCode/Pi client registration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inkling_station import clients, metrics

SAMPLE_METRICS_1 = """
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1000
llamacpp:prompt_tokens_cached_total 9000
llamacpp:prompt_seconds_total 1.25
llamacpp:tokens_predicted_total 100
llamacpp:tokens_predicted_seconds_total 1.0
llamacpp:n_decode_total 25
llamacpp:n_tokens_max 10100
llamacpp:spec_decode_num_drafts_total 20
llamacpp:spec_decode_num_draft_tokens_total 140
llamacpp:spec_decode_num_accepted_tokens_total 80
llamacpp:prompt_tokens_seconds 800.0
llamacpp:predicted_tokens_seconds 100.0
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 18
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 16
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 12
"""

SAMPLE_METRICS_2 = """
llamacpp:prompt_tokens_total 1000
llamacpp:prompt_tokens_cached_total 9000
llamacpp:prompt_seconds_total 1.25
llamacpp:tokens_predicted_total 320
llamacpp:tokens_predicted_seconds_total 3.0
llamacpp:n_decode_total 70
llamacpp:n_tokens_max 10320
llamacpp:spec_decode_num_drafts_total 60
llamacpp:spec_decode_num_draft_tokens_total 420
llamacpp:spec_decode_num_accepted_tokens_total 260
llamacpp:prompt_tokens_seconds 800.0
llamacpp:predicted_tokens_seconds 110.0
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 54
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 48
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 36
"""


class MetricsTests(unittest.TestCase):
    def test_extract_and_tracker_request_lifecycle(self) -> None:
        tracker = metrics.Tracker(context_limit=65536)
        s1 = metrics.extract(metrics.parse_prometheus(SAMPLE_METRICS_1))
        self.assertEqual(s1["prompt_tokens_total"], 10000)
        self.assertEqual(s1["accepted_per_pos"][0], 18)

        live1 = tracker.update(s1, now=100.0)
        self.assertEqual(live1["activity"], "prefill")
        self.assertAlmostEqual(live1["cache_hit_rate"], 0.9, places=3)
        self.assertAlmostEqual(live1["tokens_per_round"], 5.0, places=2)  # 1 + 80/20
        self.assertEqual(len(live1["per_pos"]), 3)
        self.assertAlmostEqual(live1["per_pos"][0]["rate"], 0.9, places=2)

        s2 = metrics.extract(metrics.parse_prometheus(SAMPLE_METRICS_2))
        live2 = tracker.update(s2, now=102.0)
        self.assertEqual(live2["activity"], "idle")
        self.assertAlmostEqual(live2["tps"], 110.0, places=1)
        self.assertEqual(len(tracker.requests), 1)
        req = tracker.requests[0]
        self.assertEqual(req["output_tokens"], 220)
        self.assertAlmostEqual(req["decode_tps"], 110.0, places=1)
        self.assertAlmostEqual(req["tokens_per_round"], 1.0 + 180 / 40, places=2)
        totals = tracker.totals()
        self.assertIsNotNone(totals)
        assert totals is not None
        self.assertEqual(len(totals["accept_per_pos"]), 3)
        self.assertAlmostEqual(totals["accept_per_pos"][0], 0.9, places=2)
        self.assertAlmostEqual(totals["prefix_hit_rate"], 0.9, places=3)


class ClientsTests(unittest.TestCase):
    def test_opencode_and_pi_support_all_inkling_reasoning_levels(self) -> None:
        oc = clients.apply_opencode(
            {}, "http://127.0.0.1:8001/v1", 262144, "UD-Q4_K_XL + DFlash2 Q8", gpu_label="RTX 5090"
        )
        self.assertEqual(oc["provider"]["inkling"]["name"], "Inkling Station")
        model = oc["provider"]["inkling"]["models"]["inkling-2-mini"]
        self.assertIn("RTX 5090", model["name"])
        self.assertEqual(model["limit"]["context"], 262144)
        for lvl in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertIn(lvl, model["variants"])
            self.assertNotIn("disabled", model["variants"][lvl])

        pi = clients.apply_pi(
            {}, "http://127.0.0.1:8001/v1", 65536, "UD-IQ3_XXS + DFlash2", vision=True, gpu_label="Radeon RX 6800 XT"
        )
        prov = pi["providers"]["inkling"]
        self.assertFalse(prov["compat"]["supportsDeveloperRole"])
        entry = prov["models"][0]
        self.assertEqual(entry["id"], "inkling-2-mini")
        self.assertIn("Radeon RX 6800 XT", entry["name"])
        self.assertEqual(entry["input"], ["text", "image"])
        self.assertEqual(entry["thinkingLevelMap"]["high"], "high")
        self.assertEqual(entry["thinkingLevelMap"]["off"], "none")

    def test_atomic_write_is_idempotent_and_creates_backup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opencode.json"
            p.write_text('{"existing": true}\n', encoding="utf-8")
            updated = clients.apply_opencode(json.loads(p.read_text()), "http://127.0.0.1:8001/v1", 65536)
            backup = clients._write(p, p.read_text(), updated, trailing_newline=True)
            self.assertIsNotNone(backup)
            assert backup is not None
            self.assertTrue(Path(backup).is_file())
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertTrue(loaded["existing"])
            self.assertIn("inkling", loaded["provider"])


if __name__ == "__main__":
    unittest.main()
