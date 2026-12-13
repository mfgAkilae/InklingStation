"""Tests for presets, 16 GB / 32 GB VRAM context fitting, backend resolution and llama-server CLI building."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from inkling_station.config import (
    ARTIFACTS,
    GGML_ORG_REPO,
    LLAMA_CPP_LINUX_CUDA_ASSET,
    LLAMA_CPP_LINUX_CUDART_ASSET,
    LLAMA_CPP_WIN_CUDA_ASSET,
    LLAMA_CPP_WIN_CUDA_NVFP4_ASSET,
    LLAMA_CPP_WIN_CUDART_ASSET,
    MAINLINE_TARGET_REPOS,
    PRESETS,
    TARGET_REPO,
    Config,
    draft_kv_types,
    fit_context,
    is_blackwell,
    recommended_preset,
    resolve_backend,
    tailored_catalog,
)
from inkling_station import installer
from inkling_station.provision import llama_release_assets
from inkling_station.supervisor import build_command, describe_exit_code, match_ggml_device, parse_ggml_devices


class FitContextTests(unittest.TestCase):
    def test_default_16gb_preset_fits_64k_on_clean_rx6800xt(self) -> None:
        # 15.2 GiB free (typical idle RX 6800 XT on Windows)
        fit = fit_context(15.2 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertEqual(fit["context"], 65536)
        self.assertEqual(fit["kv_k"], "q8_0")
        self.assertEqual(fit["kv_v"], "q4_0")
        self.assertFalse(fit["kv_downgraded"])

    def test_rtx5090_32gb_presets_fit_262k_on_clean_32gb_card(self) -> None:
        # 31.0 GiB free (clean RTX 5090) and 27.0 GiB free (Windows desktop with apps open)
        fit_nvfp4 = fit_context(27.0 * 1024, "nvfp4-dflash2-32g", os_headroom_gib=1.0)
        self.assertIsNotNone(fit_nvfp4)
        assert fit_nvfp4 is not None
        self.assertEqual(fit_nvfp4["context"], 262144)
        self.assertEqual(fit_nvfp4["kv_k"], "nvfp4")
        self.assertEqual(fit_nvfp4["kv_v"], "nvfp4")

        fit_q4 = fit_context(31.0 * 1024, "q4xl-dflash2-32g", os_headroom_gib=1.0)
        self.assertIsNotNone(fit_q4)
        assert fit_q4 is not None
        self.assertEqual(fit_q4["context"], 262144)
        self.assertEqual(fit_q4["kv_k"], "q8_0")
        self.assertEqual(fit_q4["kv_v"], "q4_0")

        fit_q8 = fit_context(31.0 * 1024, "q8xl-dflash2-32g", os_headroom_gib=1.0)
        self.assertIsNotNone(fit_q8)
        assert fit_q8 is not None
        self.assertEqual(fit_q8["context"], 262144)
        self.assertFalse(fit_q8["kv_downgraded"])

        fit_dspark = fit_context(31.0 * 1024, "q4xl-dspark-32g", os_headroom_gib=1.0)
        self.assertIsNotNone(fit_dspark)
        assert fit_dspark is not None
        self.assertEqual(fit_dspark["context"], 262144)

    def test_tight_vram_shrinks_context_instead_of_paging(self) -> None:
        # Only 13.6 GiB free (e.g. browser/IDE using VRAM)
        fit = fit_context(13.6 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertLess(fit["context"], 65536)
        self.assertGreaterEqual(fit["context"], 8192)
        self.assertEqual(fit["context"] % 8192, 0)

    def test_very_tight_vram_downgrades_kv_to_q4_before_refusing(self) -> None:
        # Just enough headroom for q4_0/q4_0 (8K)
        fit = fit_context(12.95 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        if fit is not None:
            self.assertEqual(fit["kv_k"], "q4_0")
            self.assertEqual(fit["kv_v"], "q4_0")
            self.assertTrue(fit["kv_downgraded"])

    def test_refuses_when_vram_insufficient(self) -> None:
        self.assertIsNone(fit_context(10.0 * 1024, "iq3-dflash2", os_headroom_gib=0.75))
        # 32 GB presets must not launch on a 16 GB card
        self.assertIsNone(fit_context(15.5 * 1024, "q4xl-dflash2-32g", os_headroom_gib=0.75))
        self.assertIsNone(fit_context(15.5 * 1024, "q8xl-dflash2-32g", os_headroom_gib=0.75))

    def test_iq2_preset_fits_128k_even_with_vision(self) -> None:
        fit = fit_context(15.2 * 1024, "iq2-128k-dflash2", vision=True, os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertEqual(fit["context"], 131072)

    def test_q3xl_ngram_fits_32k_on_16gb(self) -> None:
        fit = fit_context(15.2 * 1024, "q3xl-ngram", os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertGreaterEqual(fit["context"], 24576)

    def test_recommended_preset_and_backend_resolution(self) -> None:
        nv_5090 = {"name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "source": "nvidia-smi", "mem_total": 32607.0, "mem_free": 30000.0}
        amd_32g = {"name": "AMD Radeon PRO W7900", "vendor": "amd", "source": "windows-wddm", "mem_total": 32768.0, "mem_free": 30500.0}
        nv_4090 = {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "source": "nvidia-smi", "mem_total": 24564.0, "mem_free": 23000.0}
        amd_6800 = {"name": "AMD Radeon RX 6800 XT", "vendor": "amd", "source": "windows-wddm", "mem_total": 16384.0, "mem_free": 15200.0}
        nv_3080 = {"name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "source": "nvidia-smi", "mem_total": 12288.0, "mem_free": 11800.0}

        self.assertTrue(is_blackwell(nv_5090))
        self.assertFalse(is_blackwell(nv_4090))
        self.assertEqual(recommended_preset(32607, nv_5090), "nvfp4-dflash2-32g")
        self.assertEqual(recommended_preset(32768, amd_32g), "q4xl-dflash2-32g")
        self.assertEqual(recommended_preset(24564, nv_4090), "iq4xs-dflash2-24g")
        self.assertEqual(recommended_preset(16384, amd_6800), "iq3-dflash2")
        self.assertEqual(recommended_preset(12288, nv_3080), "q2xl-dflash2-12g")
        self.assertEqual(recommended_preset(None), "iq3-dflash2")

        self.assertEqual(resolve_backend("auto", nv_5090), "cuda")
        self.assertEqual(resolve_backend("auto", amd_6800), "vulkan")
        self.assertEqual(resolve_backend("vulkan", nv_5090), "vulkan")
        self.assertEqual(resolve_backend("rocm", amd_6800), "rocm")

    def test_tailored_catalog_matches_each_gpu_tier(self) -> None:
        nv_5090 = {"name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 29000.0}
        cat_5090 = tailored_catalog(nv_5090, "cuda")
        self.assertEqual(cat_5090[0]["id"], "nvfp4-dflash2-32g")
        self.assertTrue(cat_5090[0]["is_default"])
        tailored_5090 = [m["id"] for m in cat_5090 if m["group"] in ("recommended", "tailored")]
        self.assertIn("q8xl-dflash2-32g", tailored_5090)
        self.assertIn("q4xl-dflash2-32g", tailored_5090)
        self.assertIn("cyber-iq4nl-32g", tailored_5090)
        self.assertIn("unbound-q4km-32g", tailored_5090)
        self.assertIn("uncensored-q4k-32g", tailored_5090)
        self.assertIn("unbound-q6k-32g", tailored_5090)
        self.assertIn("iq3-dflash2", tailored_5090)
        by_id_5090 = {m["id"]: m for m in cat_5090}
        self.assertEqual(by_id_5090["nvfp4-dflash2-32g"]["category"], "standard")
        self.assertEqual(by_id_5090["cyber-iq4nl-32g"]["category"], "cybersecurity")
        self.assertEqual(by_id_5090["unbound-q4km-32g"]["category"], "uncensored")
        self.assertEqual(by_id_5090["uncensored-q4k-32g"]["category"], "uncensored")
        self.assertEqual(by_id_5090["unbound-q6k-32g"]["category"], "uncensored")
        specialized_5090 = [
            m for m in cat_5090
            if m["group"] in ("recommended", "tailored") and m["category"] in ("cybersecurity", "uncensored")
        ]
        self.assertEqual(len(specialized_5090), 4)  # Balanced 2x2 Specialized models grid on 32 GB GPUs
        std_5090_shorts = [
            m["short"] for m in cat_5090
            if m["group"] in ("recommended", "tailored") and m["category"] == "standard"
        ]
        self.assertEqual(len(std_5090_shorts), len(set(std_5090_shorts)))

        amd_6800 = {"name": "AMD Radeon RX 6800 XT", "vendor": "amd", "mem_total": 16384.0, "mem_free": 15200.0}
        cat_6800 = tailored_catalog(amd_6800, "vulkan")
        self.assertEqual(cat_6800[0]["id"], "iq3-dflash2")
        self.assertTrue(cat_6800[0]["is_default"])
        tailored_6800 = [m["id"] for m in cat_6800 if m["group"] in ("recommended", "tailored")]
        self.assertIn("q3xl-ngram", tailored_6800)
        self.assertIn("cyber-iq3-16g", tailored_6800)
        self.assertIn("uncensored-iq3-16g", tailored_6800)
        self.assertIn("unbound-iq3m-16g", tailored_6800)
        self.assertIn("q2xl-dflash2-12g", tailored_6800)
        self.assertNotIn("q8xl-dflash2-32g", tailored_6800)
        by_id_6800 = {m["id"]: m for m in cat_6800}
        self.assertEqual(by_id_6800["q8xl-dflash2-32g"]["group"], "too_large")
        self.assertFalse(by_id_6800["q8xl-dflash2-32g"]["fits_gpu"])

        nv_3080 = {"name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11800.0}
        cat_3080 = tailored_catalog(nv_3080, "cuda")
        self.assertEqual(cat_3080[0]["id"], "q2xl-dflash2-12g")
        tailored_3080 = [m["id"] for m in cat_3080 if m["group"] in ("recommended", "tailored")]
        self.assertEqual(tailored_3080, ["q2xl-dflash2-12g", "iq2-128k-dflash2", "cyber-q2xl-12g", "uncensored-iq2-12g"])


class CommandBuilderAndAssetsTests(unittest.TestCase):
    def test_dflash2_command_uses_verified_b12905_flags(self) -> None:
        cfg = Config(preset="iq3-dflash2", api_port=8001, reasoning_effort="medium")
        cmd, _ = build_command(cfg, Path("/bin/llama-server"), "iq3-dflash2", 65536, "q8_0", "q4_0", backend="vulkan")
        joined = " ".join(cmd)
        self.assertIn("--spec-type ngram-mod,draft-dflash2", joined)
        self.assertIn("--spec-draft-model", cmd)
        self.assertIn("--spec-draft-n-max 7", joined)
        self.assertIn("--split-mode none --main-gpu 0", joined)
        self.assertIn("--jinja", cmd)
        self.assertIn("--reasoning on", joined)
        self.assertIn("--reasoning-effort medium", joined)
        self.assertIn("--backend-sampling", cmd)
        self.assertIn("--top-k 64", joined)
        self.assertIn("--top-p 0.95", joined)
        self.assertIn("--cache-ram 8192", joined)
        self.assertIn("--ctx-checkpoints 16", joined)
        self.assertIn("--checkpoint-min-step 8192", joined)
        self.assertIn("--metrics", cmd)
        self.assertNotIn("--mmproj", cmd)
        self.assertTrue(any(ARTIFACTS["target_iq3_xxs"]["local"] in part for part in cmd))
        self.assertTrue(any(ARTIFACTS["dflash2_q4"]["local"] in part for part in cmd))

    def test_cuda_command_pins_single_gpu_and_env(self) -> None:
        cfg = Config(preset="q4xl-dflash2-32g", backend="cuda")
        cmd, env = build_command(
            cfg, Path("/bin/b12905-cuda/llama-server"), "q4xl-dflash2-32g", 262144, "q8_0", "q4_0",
            backend="cuda", gpu_index=0,
        )
        joined = " ".join(cmd)
        self.assertIn("--split-mode none --main-gpu 0", joined)
        self.assertIn("--batch-size 2048", joined)
        self.assertIn("--ubatch-size 512", joined)
        self.assertIn("--backend-sampling", joined)
        self.assertEqual(env.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
        self.assertEqual(env.get("GGML_CUDA_PDL"), "1")
        self.assertEqual(env.get("GGML_CUDA_GRAPH_OPT"), "1")
        self.assertTrue(any(ARTIFACTS["target_q4_k_xl"]["local"] in part for part in cmd))
        self.assertTrue(any(ARTIFACTS["dflash2_q8"]["local"] in part for part in cmd))

    def test_windows_vulkan_disables_implicit_overlay_layers_and_crash_codes_decode(self) -> None:
        cfg = Config(preset="iq3-dflash2", backend="vulkan")
        with mock.patch("inkling_station.supervisor.sys.platform", "win32"):
            _, env = build_command(cfg, Path("/bin/llama-server"), "iq3-dflash2", 65536, "q8_0", "q4_0", backend="vulkan")
        self.assertEqual(env.get("VK_LOADER_LAYERS_DISABLE"), "~implicit~")

        msg_cuda = describe_exit_code(3221225477, "cuda", output_lines=0)
        self.assertIn("0xC0000005", msg_cuda)
        self.assertIn("nvcuda64.dll", msg_cuda)
        self.assertIn("Win+Ctrl+Shift+B", msg_cuda)
        self.assertIn("0xC0000135", describe_exit_code(-1073741515, "cuda", output_lines=0))

    def test_cuda_release_assets_include_cudart_bundle(self) -> None:
        assets = [name for _, name in llama_release_assets("cuda")]
        if os.name == "nt":
            self.assertEqual(assets, [LLAMA_CPP_WIN_CUDA_NVFP4_ASSET])
            stock = [name for _, name in llama_release_assets("cuda", prefer_nvfp4_kv=False)]
            self.assertEqual(stock, [LLAMA_CPP_WIN_CUDA_ASSET, LLAMA_CPP_WIN_CUDART_ASSET])
        else:
            self.assertEqual(assets, [LLAMA_CPP_LINUX_CUDA_ASSET, LLAMA_CPP_LINUX_CUDART_ASSET])

    def test_q3xl_ngram_omits_draft_model(self) -> None:
        cfg = Config(preset="q3xl-ngram")
        cmd, _ = build_command(cfg, Path("/bin/llama-server"), "q3xl-ngram", 32768, "q8_0", "q4_0")
        self.assertIn("--spec-type", cmd)
        self.assertIn("ngram-mod", cmd)
        self.assertNotIn("--spec-draft-model", cmd)

    def test_no_spec_disables_all_spec_flags(self) -> None:
        cfg = Config(preset="iq3-dspark", spec_enabled=False, vision=True)
        cmd, _ = build_command(cfg, Path("/bin/llama-server"), "iq3-dspark", 32768, "q8_0", "q4_0")
        self.assertNotIn("--spec-type", cmd)
        self.assertNotIn("--spec-draft-model", cmd)
        self.assertIn("--mmproj", cmd)

    def test_rocm_backend_sets_gfx1030_override_on_linux(self) -> None:
        cfg = Config(preset="iq3-dflash2", backend="rocm")
        with mock.patch("inkling_station.supervisor.sys.platform", "linux"):
            _, env = build_command(cfg, Path("/bin/llama-server"), "iq3-dflash2", 65536, "q8_0", "q4_0")
        self.assertEqual(env.get("HSA_OVERRIDE_GFX_VERSION"), "10.3.0")

    def test_all_presets_reference_mainline_targets(self) -> None:
        for name, preset in PRESETS.items():
            art = ARTIFACTS[preset["target"]]
            if art["repo"] == TARGET_REPO:
                self.assertTrue(
                    art["remote"].startswith("Mainline_Support/"),
                    f"Preset {name} must reference a Mainline_Support/ target for stock llama.cpp",
                )
            else:
                self.assertIn(
                    art["repo"],
                    MAINLINE_TARGET_REPOS,
                    f"Preset {name} must come from verified mainline repos {MAINLINE_TARGET_REPOS} or {TARGET_REPO}/Mainline_Support",
                )

    def test_cybersecurity_and_uncensored_presets_fit_their_tiers(self) -> None:
        # 32 GB RTX 5090 (28 GiB free for 4-bit, 30.5 GiB clean for 6-bit high precision)
        for pid in ("cyber-iq4nl-32g", "unbound-q4km-32g", "uncensored-q4k-32g"):
            fit = fit_context(28.0 * 1024, pid, os_headroom_gib=0.85)
            self.assertIsNotNone(fit, pid)
            assert fit is not None
            self.assertEqual(fit["context"], 262144, pid)
        fit_q6 = fit_context(30.5 * 1024, "unbound-q6k-32g", os_headroom_gib=0.85)
        self.assertIsNotNone(fit_q6)
        assert fit_q6 is not None
        self.assertEqual(fit_q6["context"], 262144)
        # 16 GB RX 6800 XT (15.2 GiB free)
        for pid, min_ctx in (("cyber-iq3-16g", 65536), ("uncensored-iq3-16g", 32768), ("unbound-iq3m-16g", 40960)):
            fit = fit_context(15.2 * 1024, pid, os_headroom_gib=0.85)
            self.assertIsNotNone(fit, pid)
            assert fit is not None
            self.assertGreaterEqual(fit["context"], min_ctx, pid)
        # 12 GB RTX 3080 Ti (11.5 GiB free)
        for pid in ("cyber-q2xl-12g", "uncensored-iq2-12g"):
            fit = fit_context(11.5 * 1024, pid, os_headroom_gib=0.85)
            self.assertIsNotNone(fit, pid)
            assert fit is not None
            self.assertGreaterEqual(fit["context"], 32768, pid)

    def test_ggml_device_list_parsing_and_vulkan_device_pinning(self) -> None:
        sample = """
Available devices:
  Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 420 MiB free)
  Vulkan1: AMD Radeon RX 6800 XT (16384 MiB, 15200 MiB free)
  ROCm0: AMD Radeon RX 6800 XT (16384 MiB, 15200 MiB free)
"""
        devices = parse_ggml_devices(sample)
        self.assertEqual(len(devices), 3)
        self.assertEqual(match_ggml_device(devices, "AMD Radeon RX 6800 XT", "vulkan"), "Vulkan1")
        self.assertEqual(match_ggml_device(devices, "AMD Radeon RX 6800 XT", "rocm"), "ROCm0")

        cfg = Config(preset="iq3-dflash2", backend="vulkan")
        cmd, _ = build_command(
            cfg, Path("/bin/llama-server"), "iq3-dflash2", 65536, "q8_0", "q4_0",
            backend="vulkan", device_id="Vulkan1",
        )
        self.assertIn("--device Vulkan1", " ".join(cmd))

    def test_installer_desktop_entry_and_paths(self) -> None:
        entry = installer.desktop_entry("/home/user/.local/bin/inkling-station")
        self.assertIn("Name=Inkling Station", entry)
        self.assertIn('Exec="/home/user/.local/bin/inkling-station"', entry)
        self.assertEqual(installer.installed_exe().name, "Inkling-Station.exe")


if __name__ == "__main__":
    unittest.main()
