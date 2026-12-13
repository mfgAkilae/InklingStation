"""Tests for Inkling Station -> AI Station auto-updater, SHA-256 verification, handoff, and HTTP routes."""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from inkling_station import settings as settings_mod, updater
from inkling_station.app import Station
from inkling_station.config import Config


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class InklingUpdaterTests(unittest.TestCase):
    def test_release_selection_prefers_ai_station_and_validates_security(self) -> None:
        self.assertEqual(updater.REPO, "mfgAkilae/AIStation")
        self.assertIn("mfgAkilae/AIStation", updater.RELEASES_API)
        self.assertTrue(updater.is_newer("v1.0.0", "0.11.0"))
        self.assertFalse(updater.is_newer("v0.11.0", "0.11.0"))

        releases = [
            {"tag_name": "v2.0.0", "draft": True, "assets": []},
            {
                "tag_name": "v1.3.0-rc.1",
                "prerelease": True,
                "draft": False,
                "assets": [
                    {"name": "AI-Station-Setup-1.3.0-rc.1.exe", "size": 100,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.3.0-rc.1/AI-Station-Setup-1.3.0-rc.1.exe"},
                    {"name": "AI-Station-Setup-1.3.0-rc.1.exe.sha256", "size": 90,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.3.0-rc.1/AI-Station-Setup-1.3.0-rc.1.exe.sha256"},
                ],
            },
            {
                "tag_name": "v1.2.0",
                "prerelease": False,
                "draft": False,
                "assets": [
                    {"name": "AI-Station-Setup-1.2.0.exe", "size": 100, "browser_download_url": "https://evil.example/ai.exe"},
                    {"name": "AI-Station-Setup-1.2.0.exe.sha256", "size": 90, "browser_download_url": "https://evil.example/ai.sha256"},
                ],
            },
            {
                "tag_name": "v1.1.12",
                "name": "AI Station v1.1.12",
                "prerelease": False,
                "draft": False,
                "html_url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.1.12",
                "body": "Unified AI Station",
                "assets": [
                    {"name": "AI-Station-Setup-1.1.12.exe", "size": 44_000_000,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe"},
                    {"name": "AI-Station-Setup-1.1.12.exe.sha256", "size": 95,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe.sha256"},
                    {"name": "AI-Station-1.1.12-x86_64.AppImage", "size": 41_000_000,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-1.1.12-x86_64.AppImage"},
                    {"name": "AI-Station-1.1.12-x86_64.AppImage.sha256", "size": 95,
                     "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-1.1.12-x86_64.AppImage.sha256"},
                ],
            },
        ]
        win = updater.pick_release(releases, current_version="0.11.0", platform_name="windows")
        lin = updater.pick_release(releases, current_version="0.11.0", platform_name="linux")
        self.assertIsNotNone(win)
        assert win is not None and lin is not None
        self.assertEqual(win["target_app"], "AI Station")
        self.assertTrue(win["is_migration"])
        self.assertEqual(win["version"], "1.1.12")
        self.assertEqual(win["asset_name"], "AI-Station-Setup-1.1.12.exe")
        self.assertEqual(lin["asset_name"], "AI-Station-1.1.12-x86_64.AppImage")

    def test_sha256_verification_and_tamper_rejection(self) -> None:
        payload = b"fake-ai-station-installer-bytes"
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = "f" * 64

        class _Resp(io.BytesIO):
            def __init__(self, data: bytes):
                super().__init__(data)
                self.headers = {"Content-Length": str(len(data))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            upd_dir = Path(tmp) / "updates"
            upd_dir.mkdir()
            u = updater.Updater(Config(mock=False), mock.MagicMock(), current_version="0.11.0", allow_self_update=True)
            u.release = {
                "version": "1.1.12",
                "tag": "v1.1.12",
                "target_app": "AI Station",
                "is_migration": True,
                "title": "AI Station v1.1.12",
                "url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.1.12",
                "asset_name": "AI-Station-Setup-1.1.12.exe",
                "asset_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe",
                "asset_size": len(payload),
                "sha256_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe.sha256",
                "summary": "",
            }
            u.status = "available"
            called: list[Path] = []

            def fake_bad(url, headers=None, timeout=30):
                return _Resp(f"{bad_sha}  AI-Station-Setup-1.1.12.exe\n".encode() if url.endswith(".sha256") else payload)

            with mock.patch.object(updater, "updates_dir", return_value=upd_dir), \
                 mock.patch.object(updater, "_http_open", side_effect=fake_bad):
                u._run_install(dict(u.release), called.append)
            self.assertEqual(called, [])
            self.assertEqual(u.status, "error")
            self.assertIn("SHA-256", u.error)
            self.assertFalse((upd_dir / "AI-Station-Setup-1.1.12.exe").exists())

            u.status = "available"
            u.error = ""

            def fake_ok(url, headers=None, timeout=30):
                return _Resp(f"{good_sha}  AI-Station-Setup-1.1.12.exe\n".encode() if url.endswith(".sha256") else payload)

            with mock.patch.object(updater, "updates_dir", return_value=upd_dir), \
                 mock.patch.object(updater, "_http_open", side_effect=fake_ok):
                u._run_install(dict(u.release), called.append)
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0].read_bytes(), payload)
            self.assertEqual(u.status, "restarting")

            updater.cleanup_old_updates(upd_dir)
            self.assertEqual(list(upd_dir.iterdir()), [])

    def test_windows_handoff_uses_file_inno_mode_and_no_detached_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staged = root / "updates" / "AI-Station-Setup-1.1.12.exe"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(b"MZ" + b"\x00" * 64 + b"Inno Setup Setup Data (6.4.0)" + b"\x00" * 32)
            cfg_file = root / "inkling-station.json"
            cfg_file.write_text("{}", encoding="utf-8")
            captured: dict = {}

            def _fake_popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return mock.MagicMock()

            with mock.patch.object(os, "name", "nt"), \
                 mock.patch.object(updater.subprocess, "Popen", side_effect=_fake_popen):
                updater.spawn_handoff(
                    staged,
                    5555,
                    ["--no-window"],
                    is_migration=True,
                    migrate_config=cfg_file,
                    old_parent_pid=5550,
                    handoff_log=root / "update-handoff.log",
                )

            cmd = captured["cmd"]
            kwargs = captured["kwargs"]
            self.assertIn("-File", cmd)
            self.assertNotIn("-Command", cmd)
            detached = getattr(subprocess, "DETACHED_PROCESS", 0x8)
            self.assertEqual(kwargs["creationflags"] & detached, 0)
            self.assertEqual(kwargs["env"]["IS_INSTALL_MODE"], "inno")
            self.assertEqual(kwargs["env"]["IS_IS_MIGRATION"], "1")
            self.assertEqual(kwargs["env"]["IS_MIGRATE_CONFIG"], str(cfg_file))
            self.assertIn("--migrate-from", kwargs["env"]["IS_ARGS_JSON"])
            self.assertIn("inkling-station", kwargs["env"]["IS_ARGS_JSON"])

    def test_settings_validation_and_http_update_endpoints(self) -> None:
        cfg = Config(mock=True, station_port=_free_port(), api_port=_free_port(), open_window=False)
        cur = settings_mod.values(cfg)
        self.assertTrue(cur["check_updates"])
        merged, err, field = settings_mod.validate(cfg, cur, {"check_updates": False})
        self.assertEqual(err, "")
        self.assertEqual(field, "")
        self.assertFalse(merged["check_updates"])

        station = Station(cfg)
        station.updater._mock_release = {
            "version": "1.1.12",
            "tag": "v1.1.12",
            "target_app": "AI Station",
            "is_migration": True,
            "title": "AI Station v1.1.12",
            "url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.1.12",
            "asset_name": "AI-Station-Setup-1.1.12.exe",
            "asset_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe",
            "asset_size": 44_000_000,
            "sha256_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.12/AI-Station-Setup-1.1.12.exe.sha256",
            "summary": "Upgrade to AI Station",
        }
        station.serve()
        try:
            base = f"http://127.0.0.1:{cfg.station_port}"
            headers = {"X-Station-Token": station.token, "Content-Type": "application/json"}

            # Trigger mock check synchronously
            station.updater.check_sync(manual=True)
            req = urllib.request.Request(f"{base}/api/state", headers={"X-Station-Token": station.token})
            with urllib.request.urlopen(req, timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(state["update"]["status"], "available")
            self.assertEqual(state["update"]["available"]["target_app"], "AI Station")
            self.assertTrue(state["update"]["available"]["is_migration"])

            # Dismiss endpoint
            req2 = urllib.request.Request(f"{base}/api/update/dismiss", data=b"{}", headers=headers, method="POST")
            with urllib.request.urlopen(req2, timeout=5) as resp:
                self.assertTrue(json.loads(resp.read().decode("utf-8"))["ok"])
            self.assertTrue(station.updater.snapshot()["dismissed"])
        finally:
            station.shutdown()


if __name__ == "__main__":
    unittest.main()
