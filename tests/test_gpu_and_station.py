"""Tests for NVIDIA & AMD GPU parsers (nvidia-smi, Windows WDDM, Linux sysfs) and mock Station HTTP server."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from inkling_station import gpu
from inkling_station.app import Station
from inkling_station.config import Config
from inkling_station.setup import Setup
from inkling_station.supervisor import LogBuffer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class GpuParserTests(unittest.TestCase):
    def test_parse_nvidia_line_and_pick_strongest_discrete_gpu(self) -> None:
        rtx5090 = gpu.parse_nvidia_line("0, NVIDIA GeForce RTX 5090, 42, 18400, 32607, 14207, 310.5, 575.0, 58, 35")
        rtx3080ti = gpu.parse_nvidia_line("1, NVIDIA GeForce RTX 3080 Ti, 0, 512, 12288, 11776, 25.0, 350.0, 38, 0")
        igpu = {"index": 2, "name": "AMD Radeon(TM) Graphics", "vendor": "amd", "mem_total": 8192.0, "mem_used": 200.0, "mem_free": 7992.0}
        self.assertIsNotNone(rtx5090)
        self.assertIsNotNone(rtx3080ti)
        assert rtx5090 is not None and rtx3080ti is not None
        self.assertEqual(rtx5090["vendor"], "nvidia")
        self.assertEqual(gpu.short_name(rtx5090), "RTX 5090")

        rows = [igpu, rtx3080ti, rtx5090]
        # Default pick (empty filter) selects the strongest discrete GPU (RTX 5090)
        best = gpu.pick(rows, "")
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best["name"], "NVIDIA GeForce RTX 5090")
        # Explicit filter selects the requested GPU
        explicit = gpu.pick(rows, "3080")
        self.assertIsNotNone(explicit)
        assert explicit is not None
        self.assertEqual(explicit["name"], "NVIDIA GeForce RTX 3080 Ti")

    def test_select_relevant_gpu_prefers_free_discrete_and_handles_busy_primary(self) -> None:
        rtx5090_busy = gpu.parse_nvidia_line("0, NVIDIA GeForce RTX 5090, 92, 29500, 32607, 3107, 410.0, 575.0, 71, 60")
        rx6800xt_free = {
            "index": 1, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16384.0, "mem_used": 900.0, "mem_free": 15484.0, "source": "windows-wddm",
        }
        igpu = {
            "index": 2, "name": "AMD Radeon(TM) Graphics", "vendor": "amd",
            "mem_total": 8192.0, "mem_used": 200.0, "mem_free": 7992.0, "source": "windows-wddm",
        }
        assert rtx5090_busy is not None

        # Primary 5090 is temporarily busy (3.0 GiB free), secondary RX 6800 XT is free ->
        # keeps RTX 5090 as primary so its 32 GB / NVFP4 catalog stays visible, and exposes RX 6800 XT as alternate_free_gpu
        sel = gpu.select_relevant_gpu([igpu, rtx5090_busy, rx6800xt_free], match="", requested_backend="auto")
        self.assertEqual(sel["card"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(sel["backend"], "cuda")
        self.assertEqual(sel["recommended_preset"], "nvfp4-dflash2-32g")
        self.assertIsNotNone(sel["alternate_free_gpu"])
        self.assertEqual(sel["alternate_free_gpu"]["name"], "AMD Radeon RX 6800 XT")
        self.assertIn("3.0 GiB free", sel["reason"])
        self.assertIn("Radeon RX 6800 XT", sel["reason"])

        # Mixed small NVIDIA (4 GB) + RX 6800 XT (16 GB) -> selects RX 6800 XT (skips too-small 4 GB card)
        gtx1050 = gpu.parse_nvidia_line("0, NVIDIA GeForce GTX 1050 Ti, 0, 200, 4096, 3896, 15.0, 75.0, 34, 0")
        assert gtx1050 is not None
        sel_mixed = gpu.select_relevant_gpu([gtx1050, rx6800xt_free, igpu], match="", requested_backend="auto")
        self.assertEqual(sel_mixed["card"]["name"], "AMD Radeon RX 6800 XT")
        self.assertEqual(sel_mixed["backend"], "vulkan")

        # All discrete GPUs busy -> keeps strongest discrete GPU (RTX 5090), never falls back to iGPU
        rx6800xt_busy = {**rx6800xt_free, "mem_used": 14800.0, "mem_free": 1584.0}
        sel_busy = gpu.select_relevant_gpu([igpu, rtx5090_busy, rx6800xt_busy], match="", requested_backend="auto")
        self.assertEqual(sel_busy["card"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(sel_busy["backend"], "cuda")
        self.assertIsNone(sel_busy["alternate_free_gpu"])

    def test_parse_windows_64bit_vram_and_counters(self) -> None:
        payload = {
            "adapters": [
                {"index": 0, "name": "AMD Radeon RX 6800 XT", "mem_total": 16384, "driver": "32.0.21045"},
                {"index": 1, "name": "AMD Radeon(TM) Graphics", "mem_total": 512, "driver": "32.0.21045"},
            ],
            "counters": [
                {"luid": "luid_0x0_0x1234", "mem_used": 1152, "mem_shared": 120, "util": 4.5},
                {"luid": "luid_0x0_0x5678", "mem_used": 180, "mem_shared": 40, "util": 1.0},
            ],
        }
        rows = gpu.parse_windows_payload(payload)
        self.assertEqual(len(rows), 2)
        chosen = gpu.pick(rows, "6800")
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen["name"], "AMD Radeon RX 6800 XT")
        self.assertEqual(chosen["mem_total"], 16384.0)
        self.assertEqual(chosen["mem_used"], 1152.0)
        self.assertEqual(chosen["mem_free"], 15232.0)

    def test_linux_amdgpu_sysfs_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dev = Path(td) / "card0" / "device"
            hw = dev / "hwmon" / "hwmon1"
            hw.mkdir(parents=True)
            (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
            (dev / "device").write_text("0x73bf\n", encoding="utf-8")
            (dev / "mem_info_vram_total").write_text(str(16 * 1024 ** 3), encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(2 * 1024 ** 3), encoding="utf-8")
            (dev / "gpu_busy_percent").write_text("73\n", encoding="utf-8")
            (hw / "temp1_input").write_text("67000\n", encoding="utf-8")
            (hw / "power1_average").write_text("215000000\n", encoding="utf-8")
            (hw / "power1_cap").write_text("300000000\n", encoding="utf-8")

            rows = gpu.query_linux_sysfs(Path(td))
            self.assertEqual(len(rows), 1)
            card = rows[0]
            self.assertIn("6800 XT", card["name"])
            self.assertEqual(card["mem_total"], 16384.0)
            self.assertEqual(card["mem_free"], 14336.0)
            self.assertEqual(card["util"], 73.0)
            self.assertEqual(card["temp"], 67.0)
            self.assertEqual(card["power"], 215.0)


class StationMockIntegrationTests(unittest.TestCase):
    def test_station_http_api_and_mock_metrics_end_to_end(self) -> None:
        api_port = _free_port()
        station_port = _free_port()
        cfg = Config(
            preset="iq3-dflash2",
            preset_explicit=True,
            api_port=api_port,
            station_port=station_port,
            mock=True,
            open_window=False,
            register_clients=False,
        )
        station = Station(cfg)
        station.httpd = station.make_server()
        srv_thread = threading.Thread(target=station.httpd.serve_forever, daemon=True)
        srv_thread.start()
        station.start_background()
        station.supervisor.start("iq3-dflash2")
        try:
            # Wait briefly until at least one poll sample arrives
            for _ in range(25):
                station.poll_once()
                if station.tracker.latest and station.gpu.latest:
                    break
                time.sleep(0.1)

            base = f"http://127.0.0.1:{station_port}"
            with urllib.request.urlopen(base + "/api/ping", timeout=5) as resp:
                ping = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ping["app"], "inkling-station")

            with urllib.request.urlopen(base + "/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("Inkling Station", html)
                self.assertIn(station.token, html)
                self.assertIn("Content-Security-Policy", resp.headers)

            with urllib.request.urlopen(base + "/api/state?since=0&log=0&req=0", timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(state["state"], "ready")
            self.assertEqual(state["preset"], "iq3-dflash2")
            self.assertEqual(state["model"]["id"], "inkling-2-mini")
            self.assertEqual(state["api"]["slug"], "inkling/inkling-2-mini")
            self.assertIsNotNone(state["live"])
            self.assertIsNotNone(state["totals"])
            self.assertIsNotNone(state["gpu"])
            self.assertIn("6800 XT", state["gpu"]["name"])
            self.assertIn("setup", state)
            self.assertIn("catalog", state)
            self.assertGreaterEqual(len(state["catalog"]), 8)
            self.assertEqual(len(state["totals"]["accept_per_pos"]), 7)

            # Test /api/bye beacon
            req_bye = urllib.request.Request(f"{base}/api/bye?token={station.token}", data=b"", method="POST")
            with urllib.request.urlopen(req_bye, timeout=5) as resp:
                self.assertEqual(resp.status, 204)
            self.assertGreater(station.bye_at, 0.0)

            # Verify token guard (missing token -> 403)
            req_no_tok = urllib.request.Request(base + "/api/stop", data=b"{}", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_no_tok, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()

            # Cleanly stop with token (wait briefly for async stop thread)
            req_stop = urllib.request.Request(
                base + "/api/stop",
                data=b"{}",
                headers={"X-Station-Token": station.token, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_stop, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
            for _ in range(30):
                if station.supervisor.state == "stopped":
                    break
                time.sleep(0.05)
            self.assertEqual(station.supervisor.state, "stopped")
        finally:
            station.supervisor.stop()
            station.shutdown()

    def test_station_mock_rtx5090_preset_simulates_nvidia_cuda(self) -> None:
        api_port = _free_port()
        station_port = _free_port()
        cfg = Config(
            preset="q4xl-dflash2-32g",
            preset_explicit=True,
            api_port=api_port,
            station_port=station_port,
            mock=True,
            open_window=False,
            register_clients=False,
        )
        station = Station(cfg)
        station.httpd = station.make_server()
        srv_thread = threading.Thread(target=station.httpd.serve_forever, daemon=True)
        srv_thread.start()
        station.start_background()
        station.supervisor.start("q4xl-dflash2-32g")
        try:
            for _ in range(25):
                station.poll_once()
                if station.tracker.latest and station.gpu.latest:
                    break
                time.sleep(0.1)

            base = f"http://127.0.0.1:{station_port}"
            with urllib.request.urlopen(base + "/api/state?since=0&log=0&req=0", timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(state["preset"], "q4xl-dflash2-32g")
            self.assertEqual(state["backend"], "cuda")
            self.assertIn("RTX 5090", state["gpu"]["name"])
            self.assertEqual(state["gpu"]["mem_total"], 32607.0)
        finally:
            station.supervisor.stop()
            station.shutdown()

    def test_setup_reports_needed_for_empty_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Config(
                preset="iq3-dflash2",
                preset_explicit=True,
                models_dir=td,
                llama_server_bin=str(Path(td) / "missing-server"),
            )
            setup = Setup(cfg, LogBuffer())
            state = setup.check("iq3-dflash2")
            self.assertEqual(state, "needed")
            snap = setup.snapshot()
            self.assertEqual(snap["preset"], "iq3-dflash2")
            self.assertGreater(snap["download_gb"], 11.0)
            self.assertTrue(any("llama.cpp" in c["label"] for c in snap["checks"]))
            self.assertTrue(any("Models" in c["label"] and not c["ok"] for c in snap["checks"]))

    def test_pre_download_model_selection_updates_setup_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            api_port = _free_port()
            station_port = _free_port()
            cfg = Config(
                preset="iq3-dflash2",
                preset_explicit=True,
                api_port=api_port,
                station_port=station_port,
                models_dir=td,
                llama_server_bin=str(Path(td) / "missing-server"),
                open_window=False,
                register_clients=False,
            )
            station = Station(cfg)
            station.gpu.selection = {
                "card": {"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "mem_total": 16384.0, "mem_free": 15200.0},
                "all_gpus": [],
                "auto": True,
                "backend": "vulkan",
                "recommended_preset": "iq3-dflash2",
                "reason": "Auto-selected RX 6800 XT",
            }
            station.gpu.latest = {**station.gpu.selection["card"], "t": time.time()}
            station.setup.check("iq3-dflash2", gpu_selection=station.gpu.selection)
            station.httpd = station.make_server()
            threading.Thread(target=station.httpd.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{station_port}"
                # Switch to an alternative GPU-tailored model (q3xl-ngram) BEFORE downloading
                req = urllib.request.Request(
                    base + "/api/setup/check",
                    data=json.dumps({"preset": "q3xl-ngram", "location": td}).encode("utf-8"),
                    headers={"X-Station-Token": station.token, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(res["ok"])
                self.assertEqual(res["preset"], "q3xl-ngram")
                self.assertEqual(res["setup_state"], "needed")
                # Nothing was downloaded yet (folder stays empty)
                self.assertEqual(list(Path(td).iterdir()), [])
                # /api/state exposes tailored catalog for RX 6800 XT and reflects the new selection
                with urllib.request.urlopen(base + "/api/state?since=0&log=0&req=0", timeout=5) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(state["preset"], "q3xl-ngram")
                self.assertEqual(state["setup"]["preset"], "q3xl-ngram")
                self.assertGreater(state["setup"]["download_gb"], 13.0)
                tailored_ids = [m["id"] for m in state["catalog"] if m["group"] in ("recommended", "tailored")]
                self.assertIn("iq3-dflash2", tailored_ids)
                self.assertIn("q3xl-ngram", tailored_ids)
                self.assertNotIn("nvfp4-dflash2-32g", tailored_ids)
            finally:
                station.shutdown()


if __name__ == "__main__":
    unittest.main()
