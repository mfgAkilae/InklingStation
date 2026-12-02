import json
import tempfile
import unittest
from unittest import mock
import urllib.request
from pathlib import Path

from inkling_station import clients, settings
from inkling_station.app import Station
from inkling_station.config import (
    NATIVE_MAX_CONTEXT,
    SUBAGENT_MODEL_ID,
    Config,
    compute_subagent_context,
    fit_context,
)
from inkling_station.supervisor import build_command, server_supports_kv_type


class SettingsAndSubagentTests(unittest.TestCase):
    def test_settings_validate_context_up_to_1m_slots_and_subagents(self) -> None:
        cfg = Config(mock=True)
        cur = settings.values(cfg)

        merged, err, field = settings.validate(
            cfg,
            cur,
            {
                "context_size": NATIVE_MAX_CONTEXT,
                "kv_cache": "q4_0/q4_0",
                "slots": 3,
                "main_first": True,
                "reasoning_effort": "low",
                "draft_tokens": 7,
                "draft_sampling": "probabilistic",
                "ram_cache_gib": 32,
                "api_host": "0.0.0.0",
                "api_key": "is-ValidKey_12345678",
                "extra_env": "FOO=bar BAZ=1",
                "agents": ["t3code", "opencode", "copilot"],
            },
        )
        self.assertEqual(err, "")
        self.assertEqual(field, "")
        self.assertEqual(merged["context_size"], 1_048_576)
        self.assertEqual(merged["slots"], 3)
        self.assertTrue(merged["main_first"])
        self.assertEqual(merged["agents"], ["t3code", "opencode", "copilot"])

        # Above native 1M rejected cleanly
        _, err_hi, field_hi = settings.validate(cfg, cur, {"context_size": NATIVE_MAX_CONTEXT + 8192})
        self.assertTrue(err_hi)
        self.assertEqual(field_hi, "context_size")

        # Invalid extra_env rejected
        _, err_env, field_env = settings.validate(cfg, cur, {"extra_env": "NOT_A_PAIR"})
        self.assertTrue(err_env)
        self.assertEqual(field_env, "extra_env")

        # Same API and station port rejected
        _, err_port, field_port = settings.validate(cfg, cur, {"api_port": 8011, "station_port": 8011})
        self.assertTrue(err_port)
        self.assertEqual(field_port, "api_port")

    def test_fit_context_524k_nvfp4_and_1m_compact_q4_kv(self) -> None:
        # RTX 5090 with ~26.2 GiB free (desktop apps open): NVFP4 + q4_0/q4_0 fits full 524,288 tokens
        fit_512k = fit_context(
            26_800,
            "nvfp4-dflash2-32g",
            max_context=524_288,
            kv_override=("q4_0", "q4_0"),
            os_headroom_gib=0.85,
        )
        self.assertIsNotNone(fit_512k)
        assert fit_512k is not None
        self.assertEqual(fit_512k["context"], 524_288)
        self.assertEqual((fit_512k["kv_k"], fit_512k["kv_v"]), ("q4_0", "q4_0"))

        # Compact quant (UD-IQ3_XXS) + q4_0/q4_0 fits full 1,048,576 (1M) on a 32 GB GPU
        fit_1m = fit_context(
            29_500,
            "iq3-dflash2",
            max_context=NATIVE_MAX_CONTEXT,
            kv_override=("q4_0", "q4_0"),
            os_headroom_gib=0.85,
        )
        self.assertIsNotNone(fit_1m)
        assert fit_1m is not None
        self.assertEqual(fit_1m["context"], NATIVE_MAX_CONTEXT)

        # True FP8 KV (f8_e4m3/f8_e4m3) fits 262K on RTX 5090; non-linear IQ4_NL fits 768K on RTX 5090
        fit_fp8 = fit_context(
            27_500,
            "nvfp4-dflash2-32g",
            max_context=262_144,
            kv_override=("f8_e4m3", "f8_e4m3"),
            os_headroom_gib=0.85,
        )
        self.assertIsNotNone(fit_fp8)
        assert fit_fp8 is not None
        self.assertEqual(fit_fp8["context"], 262_144)
        self.assertEqual((fit_fp8["kv_k"], fit_fp8["kv_v"]), ("f8_e4m3", "f8_e4m3"))

        fit_iq4nl = fit_context(
            28_500,
            "nvfp4-dflash2-32g",
            max_context=786_432,
            kv_override=("iq4_nl", "iq4_nl"),
            os_headroom_gib=0.85,
        )
        self.assertIsNotNone(fit_iq4nl)
        assert fit_iq4nl is not None
        self.assertEqual(fit_iq4nl["context"], 786_432)
        self.assertEqual((fit_iq4nl["kv_k"], fit_iq4nl["kv_v"]), ("iq4_nl", "iq4_nl"))

    def test_fp8_and_iq4nl_kv_auto_map_dflash2_draft_kv_types(self) -> None:
        cfg = Config(mock=True, preset="nvfp4-dflash2-32g", backend="cuda")
        cur = settings.values(cfg)
        for kv_choice in ("f8_e4m3/f8_e4m3", "iq4_nl/iq4_nl"):
            merged, err, field = settings.validate(cfg, cur, {"kv_cache": kv_choice})
            self.assertEqual(err, "", kv_choice)
            self.assertEqual(field, "", kv_choice)
            self.assertEqual(merged["kv_cache"], kv_choice)

        # DFlash2 rejects f8_e4m3 in llama.cpp b12905 -> draft must auto-map to q8_0/q8_0
        cmd_fp8, _ = build_command(
            cfg, Path("/bin/llama-server"), "nvfp4-dflash2-32g", 262_144, "f8_e4m3", "f8_e4m3", backend="cuda"
        )
        self.assertEqual(cmd_fp8[cmd_fp8.index("--cache-type-k") + 1], "f8_e4m3")
        self.assertEqual(cmd_fp8[cmd_fp8.index("--cache-type-v") + 1], "f8_e4m3")
        self.assertEqual(cmd_fp8[cmd_fp8.index("--spec-draft-type-k") + 1], "q8_0")
        self.assertEqual(cmd_fp8[cmd_fp8.index("--spec-draft-type-v") + 1], "q8_0")

        # DFlash2 iq4_nl draft slows decode -> draft auto-maps to q4_0/q4_0 while target stays iq4_nl
        cmd_iq4, _ = build_command(
            cfg, Path("/bin/llama-server"), "nvfp4-dflash2-32g", 524_288, "iq4_nl", "iq4_nl", backend="cuda"
        )
        self.assertEqual(cmd_iq4[cmd_iq4.index("--cache-type-k") + 1], "iq4_nl")
        self.assertEqual(cmd_iq4[cmd_iq4.index("--cache-type-v") + 1], "iq4_nl")
        self.assertEqual(cmd_iq4[cmd_iq4.index("--spec-draft-type-k") + 1], "q4_0")
        self.assertEqual(cmd_iq4[cmd_iq4.index("--spec-draft-type-v") + 1], "q4_0")

    def test_nvfp4_kv_cache_choices_fit_and_draft_mapping(self) -> None:
        cfg = Config(mock=True, preset="nvfp4-dflash2-32g", backend="cuda")
        cur = settings.values(cfg)
        for kv_choice in ("nvfp4/nvfp4", "f8_e4m3/nvfp4", "q8_0/nvfp4"):
            merged, err, field = settings.validate(cfg, cur, {"kv_cache": kv_choice})
            self.assertEqual(err, "", kv_choice)
            self.assertEqual(field, "", kv_choice)
            self.assertEqual(merged["kv_cache"], kv_choice)

        # nvfp4/nvfp4 fits full 512K (524,288) on a 32 GB GPU with ~28.5 GiB free
        fit_512k = fit_context(
            28_500,
            "nvfp4-dflash2-32g",
            max_context=524_288,
            kv_override=("nvfp4", "nvfp4"),
            os_headroom_gib=0.85,
        )
        self.assertIsNotNone(fit_512k)
        assert fit_512k is not None
        self.assertEqual(fit_512k["context"], 524_288)
        self.assertEqual((fit_512k["kv_k"], fit_512k["kv_v"]), ("nvfp4", "nvfp4"))

        # DFlash2 supports nvfp4 natively -> nvfp4/nvfp4 stays nvfp4/nvfp4 on draft
        cmd_nvfp4, _ = build_command(
            cfg, Path("/bin/llama-server"), "nvfp4-dflash2-32g", 524_288, "nvfp4", "nvfp4", backend="cuda"
        )
        self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--cache-type-k") + 1], "nvfp4")
        self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--cache-type-v") + 1], "nvfp4")
        self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--spec-draft-type-k") + 1], "nvfp4")
        self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--spec-draft-type-v") + 1], "nvfp4")

        # f8_e4m3/nvfp4 auto-maps f8_e4m3 -> q8_0 on DFlash2 while keeping nvfp4 for V
        cmd_f8_nvfp4, _ = build_command(
            cfg, Path("/bin/llama-server"), "nvfp4-dflash2-32g", 262_144, "f8_e4m3", "nvfp4", backend="cuda"
        )
        self.assertEqual(cmd_f8_nvfp4[cmd_f8_nvfp4.index("--cache-type-k") + 1], "f8_e4m3")
        self.assertEqual(cmd_f8_nvfp4[cmd_f8_nvfp4.index("--cache-type-v") + 1], "nvfp4")
        self.assertEqual(cmd_f8_nvfp4[cmd_f8_nvfp4.index("--spec-draft-type-k") + 1], "q8_0")
        self.assertEqual(cmd_f8_nvfp4[cmd_f8_nvfp4.index("--spec-draft-type-v") + 1], "nvfp4")

        # Runtime binary capability probe cleanly distinguishes patched vs stock llama-server
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "llama-server"
            fake_bin.write_text("stub", encoding="utf-8")
            with mock.patch("inkling_station.supervisor.subprocess.run") as run_mock:
                run_mock.return_value = mock.Mock(
                    stdout="-ctk, --cache-type-k TYPE\n  allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, iq4_nl, nvfp4\n",
                    stderr="",
                )
                self.assertTrue(server_supports_kv_type(fake_bin, "nvfp4"))
            with mock.patch("inkling_station.supervisor._KV_SUPPORT_CACHE", {}), mock.patch(
                "inkling_station.supervisor.subprocess.run"
            ) as run_mock:
                run_mock.return_value = mock.Mock(
                    stdout="-ctk, --cache-type-k TYPE\n  allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, iq4_nl\n",
                    stderr="",
                )
                self.assertFalse(server_supports_kv_type(fake_bin, "nvfp4"))

    def test_compute_subagent_context_scales_cleanly(self) -> None:
        self.assertEqual(compute_subagent_context(262_144, 1, True), (0, False))
        self.assertEqual(compute_subagent_context(262_144, 2, False), (0, False))
        sub_ctx, fits = compute_subagent_context(262_144, 2, True)
        self.assertEqual(sub_ctx, 131_072)
        self.assertTrue(fits)
        sub_1m, fits_1m = compute_subagent_context(1_048_576, 4, True)
        self.assertEqual(sub_1m, 524_288)
        self.assertTrue(fits_1m)

    def test_build_command_subagents_unified_kv_probabilistic_draft_and_api_key_file(self) -> None:
        cfg = Config(
            preset="nvfp4-dflash2-32g",
            backend="cuda",
            api_host="0.0.0.0",
            api_key="is-TestSecretKey12345",
            slots=2,
            main_first=True,
            reasoning_effort="low",
            draft_tokens=7,
            draft_sampling="probabilistic",
            ram_cache_gib=16,
            extra_env="CUSTOM_FLAG=42",
        )
        cmd, env = build_command(
            cfg,
            Path("/bin/llama-server"),
            "nvfp4-dflash2-32g",
            524_288,
            "q4_0",
            "q4_0",
            backend="cuda",
            gpu_index=0,
        )
        self.assertIn("inkling-2-mini,inkling-2-mini-subagent", cmd)
        self.assertIn("--kv-unified", cmd)
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "2")
        self.assertEqual(cmd[cmd.index("--host") + 1], "0.0.0.0")
        self.assertIn("--api-key-file", cmd)
        self.assertNotIn("is-TestSecretKey12345", cmd)
        self.assertEqual(cmd[cmd.index("--cache-ram") + 1], "16384")
        self.assertEqual(cmd[cmd.index("--samplers") + 1], "top_k;top_p;temperature")
        self.assertEqual(cmd[cmd.index("--spec-draft-sampling") + 1], "probabilistic")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-k") + 1], "q4_0")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-v") + 1], "q4_0")
        self.assertEqual(env["CUSTOM_FLAG"], "42")

    def test_clients_register_subagent_and_all_five_agents(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oc_file = root / "opencode.json"
            pi_file = root / "models.json"
            dsh_dir = root / "dsh"
            (dsh_dir / "profiles" / "desktop").mkdir(parents=True)
            vs_dir = root / "vscode_user"
            vs_dir.mkdir(parents=True)
            t3_dir = root / "t3"
            t3_dir.mkdir(parents=True)
            key_file = root / "api-key"

            report = clients.sync_all(
                "http://127.0.0.1:8001/v1",
                524_288,
                "NVFP4 + DFlash2 Q8",
                vision=True,
                write=True,
                gpu_label="RTX 5090",
                slots=2,
                api_key="is-SecretKey999999",
                key_file=key_file,
                subagent=262_144,
                reasoning_effort="low",
                agents=("t3code", "opencode", "pi", "deepseek", "copilot"),
                opencode_file=oc_file,
                pi_file=pi_file,
                deepseek_dir=dsh_dir,
                copilot_folders=[vs_dir],
                t3_dir=t3_dir,
            )
            for aid in ("t3code", "opencode", "pi", "deepseek", "copilot"):
                self.assertEqual(report[aid]["status"], "ok", f"{aid}: {report[aid]}")

            oc = json.loads(oc_file.read_text(encoding="utf-8"))
            self.assertIn(SUBAGENT_MODEL_ID, oc["provider"]["inkling"]["models"])
            self.assertEqual(oc["provider"]["inkling"]["models"][SUBAGENT_MODEL_ID]["limit"]["context"], 262_144)
            self.assertEqual(oc["provider"]["inkling"]["options"]["apiKey"], f"{{file:{key_file}}}")

            pi = json.loads(pi_file.read_text(encoding="utf-8"))
            pi_ids = [m["id"] for m in pi["providers"]["inkling"]["models"]]
            self.assertIn(SUBAGENT_MODEL_ID, pi_ids)
            self.assertEqual(pi["providers"]["inkling"]["apiKey"], "is-SecretKey999999")

            dsh_yml = (dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").read_text(encoding="utf-8")
            self.assertIn("inkling-station:", dsh_yml)
            self.assertIn(f"id: {SUBAGENT_MODEL_ID}", dsh_yml)
            self.assertIn("INKLING_STATION_API_KEY=is-SecretKey999999", (dsh_dir / ".env").read_text(encoding="utf-8"))

            cp = json.loads((vs_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))
            cp_ids = [m["id"] for m in cp[0]["models"]]
            self.assertIn(SUBAGENT_MODEL_ID, cp_ids)

    def test_station_settings_http_get_post_pending_and_apply_on_restart(self) -> None:
        cfg = Config(mock=True, preset="nvfp4-dflash2-32g", api_port=0, station_port=0)
        import socket
        with socket.socket() as s1, socket.socket() as s2:
            s1.bind(("127.0.0.1", 0))
            s2.bind(("127.0.0.1", 0))
            cfg.api_port = s1.getsockname()[1]
            cfg.station_port = s2.getsockname()[1]
        station = Station(cfg)
        station.serve()
        try:
            station.supervisor.start("nvfp4-dflash2-32g")
            headers = {"X-Station-Token": station.token, "Content-Type": "application/json"}

            req = urllib.request.Request(f"http://127.0.0.1:{cfg.station_port}/api/settings", headers=headers)
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
            self.assertEqual(data["limits"]["context_size"][1], NATIVE_MAX_CONTEXT)
            self.assertTrue(data["running"])

            # Save model settings while running -> staged as pending
            post = urllib.request.Request(
                f"http://127.0.0.1:{cfg.station_port}/api/settings",
                data=json.dumps({
                    "values": {
                        "context_size": 524_288,
                        "kv_cache": "q4_0/q4_0",
                        "slots": 2,
                        "main_first": True,
                        "close_action": "keep",
                    }
                }).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(post, timeout=3) as resp:
                saved = json.loads(resp.read())
            self.assertTrue(saved["ok"])
            self.assertIn("context_size", saved["pending"])
            self.assertIn("main_first", saved["pending"])
            self.assertEqual(station.config.close_action, "keep")  # APP_KEY applied immediately

            # Apply pending on next start
            station.supervisor.stop()
            station.supervisor.start("nvfp4-dflash2-32g")
            self.assertEqual(station.supervisor.context, 524_288)
            self.assertEqual(station.supervisor.slots, 2)
            self.assertEqual(station.supervisor.subagent_context, 262_144)
        finally:
            station.shutdown()

    def test_one_click_model_switch_and_settings_preset_options(self) -> None:
        import socket
        import time

        cfg = Config(mock=True, preset="nvfp4-dflash2-32g", api_port=0, station_port=0)
        with socket.socket() as s1, socket.socket() as s2:
            s1.bind(("127.0.0.1", 0))
            s2.bind(("127.0.0.1", 0))
            cfg.api_port = s1.getsockname()[1]
            cfg.station_port = s2.getsockname()[1]
        station = Station(cfg)
        station.serve()
        try:
            station.supervisor.start("nvfp4-dflash2-32g")
            headers = {"X-Station-Token": station.token, "Content-Type": "application/json"}

            # Settings exposes dynamic preset_options including Cybersecurity & Uncensored models
            req = urllib.request.Request(f"http://127.0.0.1:{cfg.station_port}/api/settings", headers=headers)
            with urllib.request.urlopen(req, timeout=3) as resp:
                sdata = json.loads(resp.read())
            opt_ids = {o["id"] for o in sdata["preset_options"]}
            self.assertIn("cyber-iq4nl-32g", opt_ids)
            self.assertIn("unbound-q4km-32g", opt_ids)
            self.assertIn("unbound-q6k-32g", opt_ids)

            # Reject unknown preset cleanly
            bad = urllib.request.Request(
                f"http://127.0.0.1:{cfg.station_port}/api/model/switch",
                data=json.dumps({"preset": "does-not-exist"}).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(bad, timeout=3) as resp:
                bad_res = json.loads(resp.read())
            self.assertFalse(bad_res["ok"])

            # One-click switch to Cybersecurity model
            sw = urllib.request.Request(
                f"http://127.0.0.1:{cfg.station_port}/api/model/switch",
                data=json.dumps({"preset": "cyber-iq4nl-32g"}).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(sw, timeout=3) as resp:
                sw_res = json.loads(resp.read())
            self.assertTrue(sw_res["ok"])
            self.assertEqual(sw_res["preset"], "cyber-iq4nl-32g")

            deadline = time.time() + 6.0
            while time.time() < deadline:
                if station.supervisor.preset == "cyber-iq4nl-32g" and not station._switching_to:
                    break
                time.sleep(0.1)
            self.assertEqual(station.supervisor.preset, "cyber-iq4nl-32g")
            st = station.state_json()
            cyber_row = next(m for m in st["catalog"] if m["id"] == "cyber-iq4nl-32g")
            self.assertTrue(cyber_row["active"])
            self.assertTrue(cyber_row["installed"])
        finally:
            station.shutdown()


if __name__ == "__main__":
    unittest.main()
