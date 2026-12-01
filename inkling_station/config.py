"""Konfiguration, Presets, VRAM-Budgetmodell und Pfadverwaltung fuer Inkling Station."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

MODEL_ID = "inkling-2-mini"
MODEL_TITLE = "Inkling 2 Mini"
MODEL_SUBTITLE = "26.4B Looped MoE (5.4B eff.) · llama.cpp Vulkan/ROCm"
CONFIG_NAME = "inkling-station.json"
OUTPUT_LIMIT = 32768

LLAMA_CPP_TAG = "b12905"
LLAMA_CPP_WIN_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip"
LLAMA_CPP_LINUX_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"

TARGET_REPO = "unsloth/Inkling-2-Mini-GGUF"
TARGET_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
DFLASH2_REPO = "maternion/Inkling-2-Mini-DFlash2-GGUF"
DFLASH2_REV = "99bde2f1a9da85b636037de946040c4c98623f08"

# Artefakt-Katalog (alle Ziel-GGUFs kommen bewusst aus Mainline_Support/, nicht aus dem Repo-Root!)
ARTIFACTS: dict[str, dict] = {
    "target_iq3_xxs": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file",
        "local": "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "bytes": 11_663_310_784,
        "role": "target",
    },
    "target_q3_k_xl": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file",
        "local": "Inkling-2-Mini-UD-Q3_K_XL.gguf",
        "bytes": 13_631_779_296,
        "role": "target",
    },
    "target_iq2_xxs": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file",
        "local": "Inkling-2-Mini-UD-IQ2_XXS.gguf",
        "bytes": 8_486_237_632,
        "role": "target",
    },
    "target_q4_k_xl": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file",
        "local": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "bytes": 17_629_760_736,
        "role": "target",
    },
    "dflash2_q4": {
        "repo": DFLASH2_REPO,
        "rev": DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
        "local": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
        "bytes": 299_939_232,
        "role": "drafter",
    },
    "dflash2_q8": {
        "repo": DFLASH2_REPO,
        "rev": DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf",
        "local": "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf",
        "bytes": 537_695_136,
        "role": "drafter",
    },
    "dspark_q8": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file",
        "local": "dspark-Inkling-2-Mini-Q8_0.gguf",
        "bytes": 503_889_952,
        "role": "drafter",
    },
    "mmproj_f16": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "mmproj-F16.gguf",
        "local": "mmproj-F16.gguf",
        "bytes": 639_348_160,
        "role": "mmproj",
    },
}

# Inkling-2-Mini KV-Geometrie:
# 24 physische Layer -> 48 logische Layer (Prelude 0..5, Loop Core 6..17 x3, Coda 18..23).
# Davon nur 4 physische / 8 logische Global-Attention-Layer (GQA: 8 KV-Heads x dim 128),
# die uebrigen 40 logischen Layer sind Sliding-Window-Attention (W=1024 -> konstanter Mini-Sockel).
# Bytes/Token fuer 8 globale Layer (K + V, inkl. Quant-Skalen):
KV_BYTES_PER_TOKEN: dict[tuple[str, str], int] = {
    ("f16", "f16"): 32_768,
    ("q8_0", "q8_0"): 17_600,
    ("q8_0", "q4_0"): 13_600,
    ("q4_0", "q4_0"): 9_600,
}

# Fester Runtime-/SWA-1024-/Vulkan-Scratch-Sockel in GiB (ohne Gewichte und ohne globalen KV-Pool)
RUNTIME_BASE_GIB = 0.95
DRAFTER_RUNTIME_GIB = 0.25
VISION_RUNTIME_GIB = 0.72  # mmproj-F16 (~0.60 GiB) + Vision-Scratch
OS_HEADROOM_WIN_GIB = 0.75  # Puffer gegen Windows-WDDM-Auslagerung
OS_HEADROOM_LINUX_GIB = 0.35

MIN_FIT_CONTEXT = 8192
FIT_STEP = 8192

PRESETS: dict[str, dict] = {
    "iq3-dflash2": {
        "label": "IQ3_XXS + DFlash2 Q4 (64K, Default)",
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q4",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 65536,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2",
        "note": "Empfohlener 16-GB-Sweetspot: 11,7 GB Target + 0,3 GB DFlash2 Q4 + ngram-mod, bis 64K Kontext.",
    },
    "iq3-dflash2-q8": {
        "label": "IQ3_XXS + DFlash2 Q8 (48K)",
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q8",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2 Q8",
        "note": "Nahezu verlustfreier Q8_0-Drafter (538 MB) fuer maximale Draft-Akzeptanz bei 16 GB VRAM.",
    },
    "iq3-dspark": {
        "label": "IQ3_XXS + DSpark Q8 (48K)",
        "target": "target_iq3_xxs",
        "drafter": "dspark_q8",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DSpark",
        "note": "Semi-autoregressiver DSpark-Drafter (Mainline-Format) + ngram-mod fuer A/B-Vergleich gegen DFlash2.",
    },
    "q3xl-ngram": {
        "label": "Q3_K_XL + ngram-mod (32K, Max 3-Bit)",
        "target": "target_q3_k_xl",
        "drafter": None,
        "spec_type": "ngram-mod",
        "draft_n_max": 16,
        "context": 32768,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q3_K_XL + ngram",
        "note": "Hoechste 3-Bit-Qualitaet in 16 GB (13,6 GB Target), 0 MB Drafter-VRAM durch reines ngram-mod.",
    },
    "iq2-128k-dflash2": {
        "label": "IQ2_XXS + DFlash2 Q8 (128K, Long-Ctx)",
        "target": "target_iq2_xxs",
        "drafter": "dflash2_q8",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ2_XXS + DFlash2",
        "note": "Kompaktes 8,5-GB-Target mit Luft fuer 128K Kontext, Q8-KV und optional Vision (mmproj).",
    },
    "q4xl-dflash2-32g": {
        "label": "Q4_K_XL + DFlash2 Q8 (128K · >=24 GB Referenz)",
        "target": "target_q4_k_xl",
        "drafter": "dflash2_q8",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DFlash2 (Ref)",
        "note": "Referenzprofil fuer 24/32-GB-Karten (z. B. A/B-Test auf RTX 5090). Passt nicht in 16 GB!",
    },
}

VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def preset_weights_gib(preset_name: str, vision: bool = False) -> float:
    """Gesamter fester VRAM-Bedarf (Target + Drafter + Runtime + optional Vision) in GiB."""
    preset = PRESETS[preset_name]
    total_bytes = ARTIFACTS[preset["target"]]["bytes"]
    runtime = RUNTIME_BASE_GIB
    if preset.get("drafter"):
        total_bytes += ARTIFACTS[preset["drafter"]]["bytes"]
        runtime += DRAFTER_RUNTIME_GIB
    if vision:
        runtime += VISION_RUNTIME_GIB
    return total_bytes / (1024 ** 3) + runtime


def estimate_kv_gib(context: int, kv_k: str, kv_v: str, max_seqs: int = 1) -> float:
    bpt = KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 17_600)
    return (context * max_seqs * bpt) / (1024 ** 3)


def fit_context(
    free_mib: float,
    preset_name: str,
    max_context: int | None = None,
    vision: bool = False,
    os_headroom_gib: float | None = None,
) -> dict | None:
    """Berechnet das groesste sichere Kontextfenster ohne WDDM-/RAM-Auslagerung.

    Gibt ein Dict {context, kv_gib, fixed_gib, needed_gib, kv_k, kv_v} zurueck,
    oder None wenn selbst MIN_FIT_CONTEXT nicht in den freien VRAM passt.
    """
    preset = PRESETS[preset_name]
    target_ctx = max_context or preset["context"]
    headroom = os_headroom_gib
    if headroom is None:
        headroom = OS_HEADROOM_WIN_GIB if os.name == "nt" else OS_HEADROOM_LINUX_GIB
    fixed_gib = preset_weights_gib(preset_name, vision=vision)
    available_for_kv = free_mib / 1024.0 - fixed_gib - headroom
    if available_for_kv <= 0:
        return None
    kv_k, kv_v = preset["kv_k"], preset["kv_v"]
    bpt = KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 17_600)
    max_seqs = preset.get("max_seqs", 1)
    # 1.05 Sicherheitsfaktor fuer Block-Fragmentierung & Metadaten
    raw_tokens = int((available_for_kv * (1024 ** 3)) / (bpt * max_seqs * 1.05))
    fitted = min(target_ctx, (raw_tokens // FIT_STEP) * FIT_STEP)
    if fitted < MIN_FIT_CONTEXT:
        # Falls q8_0/q4_0 knapp scheitert, pruefen ob q4_0/q4_0 >= MIN_FIT_CONTEXT rettet
        if (kv_k, kv_v) != ("q4_0", "q4_0"):
            bpt_q4 = KV_BYTES_PER_TOKEN[("q4_0", "q4_0")]
            raw_q4 = int((available_for_kv * (1024 ** 3)) / (bpt_q4 * max_seqs * 1.05))
            fitted_q4 = min(target_ctx, (raw_q4 // FIT_STEP) * FIT_STEP)
            if fitted_q4 >= MIN_FIT_CONTEXT:
                kv_gib = estimate_kv_gib(fitted_q4, "q4_0", "q4_0", max_seqs)
                return {
                    "context": fitted_q4,
                    "kv_gib": round(kv_gib, 2),
                    "fixed_gib": round(fixed_gib, 2),
                    "needed_gib": round(fixed_gib + kv_gib + headroom, 2),
                    "kv_k": "q4_0",
                    "kv_v": "q4_0",
                    "kv_downgraded": True,
                }
        return None
    kv_gib = estimate_kv_gib(fitted, kv_k, kv_v, max_seqs)
    return {
        "context": fitted,
        "kv_gib": round(kv_gib, 2),
        "fixed_gib": round(fixed_gib, 2),
        "needed_gib": round(fixed_gib + kv_gib + headroom, 2),
        "kv_k": kv_k,
        "kv_v": kv_v,
        "kv_downgraded": False,
    }


@dataclass
class Config:
    preset: str = "iq3-dflash2"
    backend: str = "vulkan"  # "vulkan" (Windows & Linux) | "rocm" (Linux HIP gfx1030)
    api_port: int = 8001
    station_port: int = 8011
    lan: bool = False
    autostart: bool = True
    close_action: str = "stop"  # "stop" | "keep"
    gpu_match: str = "6800"
    reasoning_effort: str = "medium"
    vision: bool = False
    spec_enabled: bool = True
    fit_context: bool = True
    register_clients: bool = True
    open_window: bool = True
    cache_ram_mib: int = 8192
    ctx_checkpoints: int = 32
    checkpoint_min_step: int = 1024
    llama_server_bin: str = ""  # leer: automatisch aus <work_dir>/bin/ oder PATH
    models_dir: str = ""  # leer: <work_dir>/models
    extra_args: str = ""
    mock: bool = False
    config_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def api_base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}/v1"

    def resolved_work_dir(self) -> Path:
        return app_dir()

    def resolved_models_dir(self) -> Path:
        if self.models_dir:
            return Path(self.models_dir)
        return self.resolved_work_dir() / "models"

    def resolved_bin_dir(self) -> Path:
        return self.resolved_work_dir() / "bin"

    def validate(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"Unbekanntes Preset: {self.preset}")
        if self.backend not in ("vulkan", "rocm"):
            raise ValueError("backend muss 'vulkan' oder 'rocm' sein")
        if self.close_action not in ("stop", "keep"):
            raise ValueError("close_action muss 'stop' oder 'keep' sein")
        if self.reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort muss eines von {VALID_REASONING_EFFORTS} sein")
        for name in ("api_port", "station_port"):
            port = getattr(self, name)
            if not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError(f"{name} muss zwischen 1 und 65535 liegen")


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        path = Path(base) / "InklingStation"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        path = Path(base) / "inkling-station"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resource_path(name: str) -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "inkling_station" / name
    return Path(__file__).resolve().parent / name


_FILE_KEYS = {
    "preset": str,
    "backend": str,
    "api_port": int,
    "station_port": int,
    "lan": bool,
    "autostart": bool,
    "close_action": str,
    "gpu_match": str,
    "reasoning_effort": str,
    "vision": bool,
    "spec_enabled": bool,
    "fit_context": bool,
    "register_clients": bool,
    "open_window": bool,
    "cache_ram_mib": int,
    "ctx_checkpoints": int,
    "checkpoint_min_step": int,
    "llama_server_bin": str,
    "models_dir": str,
    "extra_args": str,
}


def settings_path() -> Path:
    return data_dir() / CONFIG_NAME


def save_settings(values: dict) -> Path:
    path = settings_path()
    current: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            current = loaded
    current.update(values)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_config(explicit_path: str | None = None, overrides: dict | None = None) -> Config:
    config = Config()
    path = Path(explicit_path) if explicit_path else app_dir() / CONFIG_NAME
    if not explicit_path and not path.is_file():
        path = settings_path()
    file_values: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: Konfiguration muss ein JSON-Objekt sein")
        file_values = loaded
        config.config_path = str(path)
    elif explicit_path:
        raise FileNotFoundError(explicit_path)
    for key, kind in _FILE_KEYS.items():
        if key not in file_values:
            continue
        value = file_values[key]
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ValueError(f"{path}: '{key}' hat einen falschen Typ")
        setattr(config, key, value)
    for key, value in (overrides or {}).items():
        if value is not None:
            setattr(config, key, value)
    config.validate()
    return config
