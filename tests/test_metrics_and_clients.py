"""Tests for llama-server b12905 Prometheus /metrics parsing and OpenCode/Pi client registration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inkling_station import clients, metrics
from inkling_station.config import Config
from inkling_station.supervisor import Supervisor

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

    def test_live_slots_streaming_no_completion_spike_and_64pos_trimming(self) -> None:
        """Verify real b12905 behavior: frozen /metrics during decode, live /slots rates, zero completion spike, trimmed 64-pos bars."""
        tracker = metrics.Tracker(context_limit=262144)

        def make_metrics(running: int, prompt_new: int, prompt_cached: int, prompt_s: float, gen: int, gen_s: float, drafts: int, acc: int) -> dict:
            lines = [
                f"llamacpp:prompt_tokens_total {prompt_new}",
                f"llamacpp:prompt_tokens_cached_total {prompt_cached}",
                f"llamacpp:prompt_seconds_total {prompt_s}",
                f"llamacpp:tokens_predicted_total {gen}",
                f"llamacpp:tokens_predicted_seconds_total {gen_s}",
                f"llamacpp:n_tokens_max {prompt_new + prompt_cached + gen}",
                f"llamacpp:spec_decode_num_drafts_total {drafts}",
                f"llamacpp:spec_decode_num_draft_tokens_total {drafts * 7}",
                f"llamacpp:spec_decode_num_accepted_tokens_total {acc}",
                "llamacpp:prompt_tokens_seconds 0",
                "llamacpp:predicted_tokens_seconds 0",
                f"llamacpp:requests_processing {running}",
                "llamacpp:requests_deferred 0",
            ]
            # Emit 64 positions like real llama.cpp b12905 (positions 7..63 are 0)
            for pos in range(64):
                val = max(0, drafts - pos * 10) if pos < 7 else 0
                lines.append(f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{pos}"}} {val}')
            return metrics.extract(metrics.parse_prometheus("\n".join(lines)))

        # Tick 0: idle baseline
        tracker.update(make_metrics(0, 0, 0, 0.0, 0, 0.0, 0, 0), now=100.0, slots=[{"id": 0, "n_ctx": 262144, "is_processing": False}])
        # Tick 1: prefill running (/metrics still 0, /slots shows live prompt progress)
        live_pf = tracker.update(
            make_metrics(1, 0, 0, 0.0, 0, 0.0, 0, 0),
            now=101.0,
            slots=[{"id": 0, "id_task": 7, "n_ctx": 262144, "is_processing": True, "n_prompt_tokens": 4000, "n_prompt_tokens_processed": 2500, "next_token": [{"n_decoded": 0}]}],
        )
        self.assertEqual(live_pf["activity"], "prefill")
        self.assertEqual(live_pf["tps"], 0.0)
        self.assertGreater(live_pf["prompt_tps"], 2000.0)
        self.assertAlmostEqual(live_pf["prefill_progress"], 0.625, places=3)

        # Tick 2..4: live decode (/metrics tokens_predicted_total STILL frozen at 0; /slots n_decoded advances at 180 tok/s!)
        live_d1 = tracker.update(
            make_metrics(1, 0, 0, 0.0, 0, 0.0, 0, 0),
            now=102.0,
            slots=[{"id": 0, "id_task": 7, "n_ctx": 262144, "is_processing": True, "n_prompt_tokens": 4000, "n_prompt_tokens_processed": 4000, "next_token": [{"n_decoded": 180}]}],
        )
        self.assertEqual(live_d1["activity"], "decode")
        self.assertAlmostEqual(live_d1["tps"], 180.0, delta=5.0)
        self.assertEqual(live_d1["n_gen"], 180)

        live_d2 = tracker.update(
            make_metrics(1, 0, 0, 0.0, 0, 0.0, 0, 0),
            now=103.0,
            slots=[{"id": 0, "id_task": 7, "n_ctx": 262144, "is_processing": True, "n_prompt_tokens": 4000, "n_prompt_tokens_processed": 4000, "next_token": [{"n_decoded": 360}]}],
        )
        self.assertEqual(live_d2["activity"], "decode")
        self.assertAlmostEqual(live_d2["tps"], 180.0, delta=5.0)

        # Tick 5: request finishes -> /metrics flushes 5000 tokens at once (must NOT create a 2500 tok/s spike!)
        live_done = tracker.update(
            make_metrics(0, 4000, 0, 1.5, 5000, 27.78, 1500, 3500),
            now=104.0,
            slots=[{"id": 0, "id_task": 7, "n_ctx": 262144, "is_processing": False, "n_prompt_tokens": 9000, "next_token": [{"n_decoded": 0}]}],
        )
        self.assertEqual(live_done["activity"], "idle")
        self.assertEqual(live_done["tps"], 0.0)
        self.assertEqual(len(tracker.requests), 1)
        self.assertAlmostEqual(tracker.requests[0]["decode_tps"], 180.0, delta=0.5)
        totals = tracker.totals()
        assert totals is not None
        # 64 raw buckets trimmed down to the 7 active draft positions
        self.assertEqual(len(totals["accept_per_pos"]), 7)
        self.assertAlmostEqual(totals["decode_tps_avg"], 180.0, delta=0.5)

        # Second request completes -> newest-first order puts seq=2 at requests[0]
        tracker.update(make_metrics(1, 4000, 0, 1.5, 5000, 27.78, 1500, 3500), now=106.0)
        tracker.update(make_metrics(0, 4100, 9000, 1.6, 5400, 29.78, 1600, 3800), now=108.0)
        self.assertEqual(len(tracker.requests), 2)
        self.assertEqual(tracker.requests[0]["seq"], 2)
        self.assertEqual(tracker.requests[1]["seq"], 1)

    def test_supervisor_slot_log_parser_tracks_live_prefill_and_decode(self) -> None:
        sup = Supervisor(Config(preset="nvfp4-dflash2-32g"))
        sup._parse_slot_line("1.09.785.724 I slot launch_slot_: id  0 | task 57 | processing task, is_child = 0")
        self.assertTrue(sup.live_slot()["active"])
        self.assertEqual(sup.live_slot()["phase"], "prefill")
        sup._parse_slot_line("1.13.612.483 I slot print_timing: id  0 | task 57 | prompt processing, n_tokens =  12288, progress = 0.47, t =   3.76 s / 3265.83 tokens per second")
        self.assertAlmostEqual(sup.live_slot()["prefill_tps"], 3265.83, places=1)
        self.assertAlmostEqual(sup.live_slot()["prefill_progress"], 0.47, places=2)
        sup._parse_slot_line("1.48.745.079 I slot print_timing: id  0 | task 57 | n_gen =   1528, tg = 165.25 t/s, tg_3s = 188.33 t/s")
        self.assertEqual(sup.live_slot()["phase"], "decode")
        self.assertEqual(sup.live_slot()["n_gen"], 1528)
        self.assertAlmostEqual(sup.live_slot()["tg_3s"], 188.33, places=1)
        sup._parse_slot_line("3.17.378.399 I slot      release: id  0 | task 57 | stop processing: n_tokens = 37089, truncated = 0")
        self.assertFalse(sup.live_slot()["active"])
        self.assertEqual(sup.live_slot()["phase"], "idle")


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

    def test_launch_window_disables_browser_gpu_context(self) -> None:
        from unittest import mock as umock
        from inkling_station import app as station_app

        captured: list[list[str]] = []

        def fake_popen(args, **_kwargs):
            captured.append(list(args))
            return umock.MagicMock()

        with tempfile.TemporaryDirectory() as td:
            fake_edge = Path(td) / "msedge.exe"
            fake_edge.write_bytes(b"")
            with umock.patch.object(station_app, "_app_browsers", return_value=[fake_edge]), \
                 umock.patch.object(station_app.subprocess, "Popen", side_effect=fake_popen):
                station_app.launch_window("http://127.0.0.1:8011/")

        self.assertEqual(len(captured), 1)
        cmd = captured[0]
        self.assertIn("--disable-gpu", cmd)
        self.assertIn("--disable-gpu-compositing", cmd)
        self.assertIn("--disable-extensions", cmd)


if __name__ == "__main__":
    unittest.main()
