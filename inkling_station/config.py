"""Settings, presets (RTX 5090 32 GB & RX 6800 XT 16 GB), VRAM budget model and path helpers."""

from __future__ import annotations

import json
import os
import shutil
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import installer

MODEL_ID = "inkling-2-mini"
MODEL_TITLE = "Inkling 2 Mini"
MODEL_SUBTITLE = "26.4B Looped MoE (5.4B eff.) · llama.cpp CUDA / Vulkan / ROCm"
CONFIG_NAME = "inkling-station.json"
OUTPUT_LIMIT = 32768

LLAMA_CPP_TAG = "b12905"
LLAMA_CPP_WIN_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip"
LLAMA_CPP_LINUX_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
LLAMA_CPP_WIN_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDART_ASSET = "cudart-llama-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_LINUX_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
LLAMA_CPP_LINUX_CUDART_ASSET = f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"

TARGET_REPO = "unsloth/Inkling-2-Mini-GGUF"
TARGET_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
DFLASH2_REPO = "maternion/Inkling-2-Mini-DFlash2-GGUF"
DFLASH2_REV = "99bde2f1a9da85b636037de946040c4c98623f08"

# Artifact catalog: all target and DSpark files intentionally come from Mainline_Support/
# (the root directory uses Unsloth's custom layout, not mainline llama.cpp's inkling2_loop).
ARTIFACTS: dict[str, dict] = {
    "target_q8_k_xl": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file",
        "local": "Inkling-2-Mini-UD-Q8_K_XL.gguf",
        "bytes": 22_867_452_896,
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
    "target_q3_k_xl": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file",
        "local": "Inkling-2-Mini-UD-Q3_K_XL.gguf",
        "bytes": 13_631_779_296,
        "role": "target",
    },
    "target_iq3_xxs": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file",
        "local": "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "bytes": 11_663_310_784,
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
    "dflash2_bf16": {
        "repo": DFLASH2_REPO,
        "rev": DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
        "local": "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
        "bytes": 1_001_164_896,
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
    "dflash2_q4": {
        "repo": DFLASH2_REPO,
        "rev": DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
        "local": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
        "bytes": 299_939_232,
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

# Inkling 2 Mini KV geometry:
# 24 physical layers -> 48 logical layers (Prelude 0..5, Loop Core 6..17 x3, Coda 18..23).
# Only 4 physical / 8 logical global attention layers (GQA: 8 KV heads x dim 128);
# the remaining 40 logical layers are sliding-window attention (W=1024 -> small constant base).
KV_BYTES_PER_TOKEN: dict[tuple[str, str], int] = {
    ("f16", "f16"): 32_768,
    ("q8_0", "q8_0"): 17_600,
    ("q8_0", "q4_0"): 13_600,
    ("q4_0", "q4_0"): 9_600,
}

RUNTIME_BASE_GIB = 0.95
DRAFTER_RUNTIME_GIB = 0.25
VISION_RUNTIME_GIB = 0.72  # mmproj-F16 (~0.60 GiB) + vision scratch
OS_HEADROOM_WIN_GIB = 0.75
OS_HEADROOM_LINUX_GIB = 0.35

MIN_FIT_CONTEXT = 8192
FIT_STEP = 8192

PRESETS: dict[str, dict] = {
    # ---- RTX 5090 / 24–32 GB ----
    "q4xl-dflash2-32g": {
        "label": "[32 GB] Q4_K_XL + DFlash2 Q8 (262K, RTX 5090 Default)",
        "tier": "32gb",
        "target": "target_q4_k_xl",
        "drafter": "dflash2_q8",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DFlash2 Q8",
        "note": "RTX 5090 speed sweet spot: 17.6 GB target + DFlash2 Q8 + ngram-mod, up to 262K context with ample VRAM headroom.",
    },
    "q8xl-dflash2-32g": {
        "label": "[32 GB] Q8_K_XL + DFlash2 BF16 (262K, Max Quality)",
        "tier": "32gb",
        "target": "target_q8_k_xl",
        "drafter": "dflash2_bf16",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q8_K_XL + DFlash2 BF16",
        "note": "Near-lossless 8-bit weights (22.9 GB) + reference BF16 drafter (1.0 GB) for 32 GB RTX 5090.",
    },
    "q4xl-dspark-32g": {
        "label": "[32 GB] Q4_K_XL + DSpark Q8 (262K, A/B)",
        "tier": "32gb",
        "target": "target_q4_k_xl",
        "drafter": "dspark_q8",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DSpark Q8",
        "note": "RTX 5090 A/B comparison with mainline DSpark drafter + ngram-mod.",
    },
    # ---- RX 6800 XT / 16 GB ----
    "iq3-dflash2": {
        "label": "[16 GB] IQ3_XXS + DFlash2 Q4 (64K, RX 6800 XT Default)",
        "tier": "16gb",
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
        "note": "RX 6800 XT sweet spot: 11.7 GB target + 0.3 GB DFlash2 Q4 + ngram-mod, up to 64K context in 16 GB.",
    },
    "iq3-dflash2-q8": {
        "label": "[16 GB] IQ3_XXS + DFlash2 Q8 (48K)",
        "tier": "16gb",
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
        "note": "Near-lossless Q8_0 drafter (538 MB) for maximum draft acceptance within 16 GB VRAM.",
    },
    "iq3-dspark": {
        "label": "[16 GB] IQ3_XXS + DSpark Q8 (48K, A/B)",
        "tier": "16gb",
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
        "note": "Mainline DSpark drafter + ngram-mod for A/B comparison against DFlash2 on 16 GB GPUs.",
    },
    "q3xl-ngram": {
        "label": "[16 GB] Q3_K_XL + ngram-mod (32K, Max 3-Bit)",
        "tier": "16gb",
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
        "note": "Highest 3-bit quality in 16 GB (13.6 GB target) with zero extra drafter VRAM via ngram-mod.",
    },
    "iq2-128k-dflash2": {
        "label": "[12–16 GB] IQ2_XXS + DFlash2 Q8 (128K, Long-Ctx / 12 GB)",
        "tier": "12gb",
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
        "note": "Compact 8.5 GB target: 128K + vision on 16 GB GPUs, or ~64K on 12 GB GPUs (e.g. RTX 3080 Ti).",
    },
}

VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
VALID_BACKENDS = ("auto", "cuda", "vulkan", "rocm")
MIN_SUPPORTED_GPU_MIB = 10_000  # Minimum dedicated VRAM to fit Inkling 2 Mini (iq2-128k-dflash2) in GPU memory


def is_local_drive(root: str) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(root) == 3  # DRIVE_FIXED
    except Exception:
        return True


def suggest_models_dir(config: Config) -> str:
    """Default folder for GGUF models: explicit config, checkout/models, or largest local Windows drive."""
    if config.models_dir:
        return config.models_dir
    if not installer.is_packaged():
        return str(app_dir() / "models")
    if os.name != "nt":
        return str(data_dir() / "models")
    best, free = "C", -1
    for letter in string.ascii_uppercase[2:]:
        root = f"{letter}:\\"
        if not is_local_drive(root):
            continue
        try:
            usage = shutil.disk_usage(root)
        except OSError:
            continue
        if usage.free > free:
            best, free = letter, usage.free
    return f"{best}:\\InklingStation\\models"


def recommended_preset(mem_total_mib: float | None) -> str:
    """Pick the best default preset based on detected GPU VRAM."""
    if not mem_total_mib:
        return "iq3-dflash2"
    if mem_total_mib >= 24000:
        return "q4xl-dflash2-32g"
    if mem_total_mib >= 14500:
        return "iq3-dflash2"
    return "iq2-128k-dflash2"


def resolve_backend(requested: str, card: dict | None) -> str:
    """Resolve 'auto' from the selected GPU vendor: NVIDIA -> cuda, AMD/other -> vulkan."""
    if requested != "auto":
        return requested
    if card:
        name = (card.get("name") or "").lower()
        source = (card.get("source") or "").lower()
        if "nvidia" in name or "geforce" in name or "rtx" in name or "quadro" in name or source == "nvidia-smi":
            return "cuda"
    return "vulkan"


def preset_weights_gib(preset_name: str, vision: bool = False) -> float:
    """Total fixed VRAM footprint (target + drafter + runtime + optional vision) in GiB."""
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
    """Compute the largest safe context window without triggering OS GPU paging."""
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
    raw_tokens = int((available_for_kv * (1024 ** 3)) / (bpt * max_seqs * 1.05))
    fitted = min(target_ctx, (raw_tokens // FIT_STEP) * FIT_STEP)
    if fitted < MIN_FIT_CONTEXT:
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
    preset_explicit: bool = False
    backend: str = "auto"  # "auto" | "cuda" | "vulkan" | "rocm"
    api_port: int = 8001
    station_port: int = 8011
    lan: bool = False
    autostart: bool = True
    close_action: str = "stop"  # "stop" | "keep"
    gpu_match: str = ""  # empty: auto-pick strongest discrete GPU (e.g. RTX 5090 or RX 6800 XT)
    reasoning_effort: str = "medium"
    vision: bool = False
    spec_enabled: bool = True
    fit_context: bool = True
    register_clients: bool = True
    open_window: bool = True
    cache_ram_mib: int = 8192
    ctx_checkpoints: int = 32
    checkpoint_min_step: int = 1024
    llama_server_bin: str = ""
    models_dir: str = ""
    extra_args: str = ""
    mock: bool = False
    config_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def api_base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}/v1"

    def resolved_work_dir(self) -> Path:
        if installer.is_packaged():
            return data_dir()
        return app_dir()

    def resolved_models_dir(self) -> Path:
        if self.models_dir:
            return Path(self.models_dir)
        return self.resolved_work_dir() / "models"

    def resolved_bin_dir(self) -> Path:
        return self.resolved_work_dir() / "bin"

    def validate(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset: {self.preset}")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}")
        if self.close_action not in ("stop", "keep"):
            raise ValueError("close_action must be 'stop' or 'keep'")
        if self.reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {VALID_REASONING_EFFORTS}")
        for name in ("api_port", "station_port"):
            port = getattr(self, name)
            if not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be between 1 and 65535")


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
            raise ValueError(f"{path}: configuration must be a JSON object")
        file_values = loaded
        config.config_path = str(path)
    elif explicit_path:
        raise FileNotFoundError(explicit_path)
    for key, kind in _FILE_KEYS.items():
        if key not in file_values:
            continue
        value = file_values[key]
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ValueError(f"{path}: '{key}' has the wrong type")
        setattr(config, key, value)
    if "preset" in file_values:
        config.preset_explicit = True
    for key, value in (overrides or {}).items():
        if value is not None:
            setattr(config, key, value)
            if key == "preset":
                config.preset_explicit = True
    config.validate()
    return config
