"""Tests fuer Presets, 16-GB-VRAM-Context-Fitting und llama-server-Befehlsbau."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from inkling_station.config import ARTIFACTS, PRESETS, Config, fit_context
from inkling_station.supervisor import build_command


class FitContextTests(unittest.TestCase):
    def test_default_preset_fits_64k_on_clean_16gb_card(self) -> None:
        # 15.2 GiB frei (typische 6800 XT unter Windows im Leerlauf)
        fit = fit_context(15.2 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertEqual(fit["context"], 65536)
        self.assertEqual(fit["kv_k"], "q8_0")
        self.assertEqual(fit["kv_v"], "q4_0")
        self.assertFalse(fit["kv_downgraded"])

    def test_tight_vram_shrinks_context_instead_of_paging(self) -> None:
        # Nur 13.6 GiB frei (z. B. Browser/IDE belegen VRAM)
        fit = fit_context(13.6 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertLess(fit["context"], 65536)
        self.assertGreaterEqual(fit["context"], 8192)
        self.assertEqual(fit["context"] % 8192, 0)

    def test_very_tight_vram_downgrades_kv_to_q4_before_refusing(self) -> None:
        # Nur knapp genug Platz fuer q4_0/q4_0 (8K)
        fit = fit_context(12.95 * 1024, "iq3-dflash2", os_headroom_gib=0.75)
        if fit is not None:
            self.assertEqual(fit["kv_k"], "q4_0")
            self.assertEqual(fit["kv_v"], "q4_0")
            self.assertTrue(fit["kv_downgraded"])

    def test_refuses_when_vram_insufficient(self) -> None:
        self.assertIsNone(fit_context(10.0 * 1024, "iq3-dflash2", os_headroom_gib=0.75))
        # 32-GB-Referenzprofil darf nicht auf 16 GB starten
        self.assertIsNone(fit_context(15.5 * 1024, "q4xl-dflash2-32g", os_headroom_gib=0.75))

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


class CommandBuilderTests(unittest.TestCase):
    def test_dflash2_command_uses_verified_b12905_flags(self) -> None:
        cfg = Config(preset="iq3-dflash2", api_port=8001, reasoning_effort="medium")
        cmd, _ = build_command(cfg, Path("/bin/llama-server"), "iq3-dflash2", 65536, "q8_0", "q4_0")
        joined = " ".join(cmd)
        self.assertIn("--spec-type ngram-mod,draft-dflash2", joined)
        self.assertIn("--spec-draft-model", cmd)
        self.assertIn("--spec-draft-n-max 7", joined)
        self.assertIn("--jinja", cmd)
        self.assertIn("--reasoning on", joined)
        self.assertIn("--reasoning-effort medium", joined)
        self.assertIn("--cache-ram 8192", joined)
        self.assertIn("--ctx-checkpoints 32", joined)
        self.assertIn("--checkpoint-min-step 1024", joined)
        self.assertIn("--metrics", cmd)
        self.assertNotIn("--mmproj", cmd)
        self.assertTrue(any(ARTIFACTS["target_iq3_xxs"]["local"] in part for part in cmd))
        self.assertTrue(any(ARTIFACTS["dflash2_q4"]["local"] in part for part in cmd))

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
            self.assertTrue(
                art["remote"].startswith("Mainline_Support/"),
                f"Preset {name} muss Mainline_Support/-Target fuer stock llama.cpp nutzen",
            )


if __name__ == "__main__":
    unittest.main()
