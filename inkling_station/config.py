"""Settings, GPU-tailored model catalog (32 GB / 24 GB / 16 GB / 12 GB), VRAM budget model and path helpers."""

from __future__ import annotations

import json
import os
import re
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

GGML_ORG_REPO = "ggml-org/Inkling-2-Mini-GGUF"
GGML_ORG_REV = "0bdc580634ceac4c4d921f452777bf44228de9af"
TARGET_REPO = "unsloth/Inkling-2-Mini-GGUF"
TARGET_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
DFLASH2_REPO = "maternion/Inkling-2-Mini-DFlash2-GGUF"
DFLASH2_REV = "99bde2f1a9da85b636037de946040c4c98623f08"

_BLACKWELL_RE = re.compile(r"rtx\s*50\d\d|rtx\s*pro\s*[456]000\s*blackwell|blackwell|\bb[12]00\b|\bgb200\b", re.I)

# Artifact catalog:
# - Official ggml-org GGUFs use mainline inkling2_loop layout natively.
# - Unsloth target and DSpark files intentionally come from Mainline_Support/ (renamed to .gguf).
ARTIFACTS: dict[str, dict] = {
    "target_nvfp4": {
        "repo": GGML_ORG_REPO,
        "rev": GGML_ORG_REV,
        "remote": "Inkling-2-Mini-NVFP4.gguf",
        "local": "Inkling-2-Mini-NVFP4.gguf",
        "bytes": 17_627_963_488,
        "role": "target",
    },
    "target_iq4_nl": {
        "repo": GGML_ORG_REPO,
        "rev": GGML_ORG_REV,
        "remote": "Inkling-2-Mini-IQ4_NL.gguf",
        "local": "Inkling-2-Mini-IQ4_NL.gguf",
        "bytes": 17_627_940_768,
        "role": "target",
    },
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
    "target_iq4_xs": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file",
        "local": "Inkling-2-Mini-UD-IQ4_XS.gguf",
        "bytes": 15_733_756_512,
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
    "target_q2_k_xl": {
        "repo": TARGET_REPO,
        "rev": TARGET_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file",
        "local": "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "bytes": 9_138_716_608,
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
    # ---- RTX 5090 / 32 GB ----
    "nvfp4-dflash2-32g": {
        "title": "NVFP4 Official + DFlash2 Q8",
        "badge": "Blackwell Native",
        "label": "[32 GB] NVFP4 Official + DFlash2 Q8 (262K, RTX 5090 Default)",
        "tier": "32gb",
        "min_vram_gib": 24,
        "blackwell_preferred": True,
        "target": "target_nvfp4",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "NVFP4 + DFlash2 Q8",
        "note": "Official ggml-org checkpoint preserving original NVFP4 experts + Q8_0 attention (KLD 0.0029 vs BF16). Best RTX 5090 default.",
    },
    "q8xl-dflash2-32g": {
        "title": "UD-Q8_K_XL + DFlash2 BF16",
        "badge": "Max Quality",
        "label": "[32 GB] Q8_K_XL + DFlash2 BF16 (262K, Max Quality)",
        "tier": "32gb",
        "min_vram_gib": 28,
        "target": "target_q8_k_xl",
        "drafter": "dflash2_bf16",
        "drafter_label": "DFlash2 BF16 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q8_K_XL + DFlash2 BF16",
        "note": "Near-lossless 8-bit dynamic weights (22.9 GB) paired with the unquantized BF16 reference drafter for 32 GB GPUs.",
    },
    "q4xl-dflash2-32g": {
        "title": "UD-Q4_K_XL + DFlash2 Q8",
        "badge": "Balanced 4-Bit",
        "label": "[24-32 GB] Q4_K_XL + DFlash2 Q8 (262K)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_q4_k_xl",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DFlash2 Q8",
        "note": "Unsloth Dynamic 4-bit XL (17.6 GB) + DFlash2 Q8 + ngram-mod. Great universal 4-bit choice for 24-32 GB NVIDIA & AMD GPUs.",
    },
    "q4xl-dspark-32g": {
        "title": "UD-Q4_K_XL + DSpark Q8",
        "badge": "DSpark A/B",
        "label": "[24-32 GB] Q4_K_XL + DSpark Q8 (262K, A/B)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_q4_k_xl",
        "drafter": "dspark_q8",
        "drafter_label": "DSpark Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DSpark Q8",
        "note": "Mainline DSpark Markov drafter + ngram-mod for A/B speed comparisons against DFlash2 on 24-32 GB GPUs.",
    },
    # ---- 24 GB (RTX 4090 / RTX 3090 / RX 7900 XTX) ----
    "iq4xs-dflash2-24g": {
        "title": "UD-IQ4_XS + DFlash2 Q8",
        "badge": "24 GB Sweet Spot",
        "label": "[24 GB] IQ4_XS + DFlash2 Q8 (262K, 24 GB Default)",
        "tier": "24gb",
        "min_vram_gib": 20,
        "target": "target_iq4_xs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "UD-IQ4_XS + DFlash2 Q8",
        "note": "Compact 4-bit dynamic quant (15.7 GB) leaving room for full 262K context + DFlash2 Q8 on 24 GB GPUs (RTX 4090/3090, RX 7900 XTX).",
    },
    "iq4nl-dflash2-24g": {
        "title": "IQ4_NL Official + DFlash2 Q8",
        "badge": "Official imatrix",
        "label": "[24 GB] IQ4_NL Official + DFlash2 Q8 (192K)",
        "tier": "24gb",
        "min_vram_gib": 22,
        "target": "target_iq4_nl",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 196608,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "IQ4_NL + DFlash2 Q8",
        "note": "Official ggml-org imatrix-calibrated 4-bit experts with Q8_0 attention/coda (17.6 GB) for non-Blackwell 24-32 GB GPUs.",
    },
    # ---- RX 6800 XT / 16 GB ----
    "iq3-dflash2": {
        "title": "UD-IQ3_XXS + DFlash2 Q4",
        "badge": "16 GB Sweet Spot",
        "label": "[16 GB] IQ3_XXS + DFlash2 Q4 (64K, RX 6800 XT Default)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 65536,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2",
        "note": "16 GB sweet spot (RX 6800 XT, RTX 4080/5080): 11.7 GB 3-bit target + DFlash2 Q4 + ngram-mod, up to 64K context.",
    },
    "iq3-dflash2-q8": {
        "title": "UD-IQ3_XXS + DFlash2 Q8",
        "badge": "Q8 Drafter",
        "label": "[16 GB] IQ3_XXS + DFlash2 Q8 (48K)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2 Q8",
        "note": "Upgrades the drafter to near-lossless Q8_0 (538 MB) for higher draft acceptance inside 16 GB VRAM.",
    },
    "iq3-dspark": {
        "title": "UD-IQ3_XXS + DSpark Q8",
        "badge": "DSpark A/B",
        "label": "[16 GB] IQ3_XXS + DSpark Q8 (48K, A/B)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dspark_q8",
        "drafter_label": "DSpark Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DSpark",
        "note": "Mainline DSpark Markov drafter + ngram-mod for A/B comparison against DFlash2 on 16 GB GPUs.",
    },
    "q3xl-ngram": {
        "title": "UD-Q3_K_XL + ngram-mod",
        "badge": "Max 3-Bit Quality",
        "label": "[16 GB] Q3_K_XL + ngram-mod (32K, Max 3-Bit)",
        "tier": "16gb",
        "min_vram_gib": 15,
        "target": "target_q3_k_xl",
        "drafter": None,
        "drafter_label": "ngram-mod (0 MB VRAM)",
        "spec_type": "ngram-mod",
        "draft_n_max": 16,
        "context": 32768,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q3_K_XL + ngram",
        "note": "Highest 3-bit precision in 16 GB (13.6 GB target) using zero-VRAM prompt n-gram drafting for fast code edits.",
    },
    # ---- 12 GB GPUs (RTX 3080 Ti / 4070 / RX 6700 XT) & 16 GB Long-Context ----
    "q2xl-dflash2-12g": {
        "title": "UD-Q2_K_XL + DFlash2 Q4",
        "badge": "12 GB / 128K",
        "label": "[12-16 GB] Q2_K_XL + DFlash2 Q4 (64-128K, 12 GB Default)",
        "tier": "12gb",
        "min_vram_gib": 11,
        "target": "target_q2_k_xl",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q2_K_XL + DFlash2 Q4",
        "note": "Best 2-bit XL quality (9.1 GB): default for 12 GB GPUs (~64K on RTX 3080 Ti), or 128K + Vision on 16 GB GPUs.",
    },
    "iq2-128k-dflash2": {
        "title": "UD-IQ2_XXS + DFlash2 Q8",
        "badge": "Smallest (8.5 GB)",
        "label": "[12-16 GB] IQ2_XXS + DFlash2 Q8 (128K, Compact)",
        "tier": "12gb",
        "min_vram_gib": 10,
        "target": "target_iq2_xxs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ2_XXS + DFlash2",
        "note": "Ultra-compact 8.5 GB target: maximum context headroom on 12 GB cards or 128K + Vision alongside heavy apps on 16 GB.",
    },
}

VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
VALID_BACKENDS = ("auto", "cuda", "vulkan", "rocm")
MIN_SUPPORTED_GPU_MIB = 10_000  # Minimum dedicated VRAM to fit Inkling 2 Mini (iq2-128k-dflash2) in GPU memory


def is_blackwell(card: dict | None) -> bool:
    if not card or not card.get("name"):
        return False
    return bool(_BLACKWELL_RE.search(card["name"]))


def gpu_vram_tier(mem_total_mib: float | None) -> str:
    if not mem_total_mib:
        return "16gb"
    if mem_total_mib >= 28000:
        return "32gb"
    if mem_total_mib >= 22000:
        return "24gb"
    if mem_total_mib >= 14500:
        return "16gb"
    return "12gb"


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


def recommended_preset(mem_total_mib: float | None, card: dict | None = None) -> str:
    """Pick the best default preset based on detected GPU VRAM and architecture."""
    if not mem_total_mib:
        return "iq3-dflash2"
    if mem_total_mib >= 28000:
        return "nvfp4-dflash2-32g" if is_blackwell(card) else "q4xl-dflash2-32g"
    if mem_total_mib >= 22000:
        return "iq4xs-dflash2-24g"
    if mem_total_mib >= 14500:
        return "iq3-dflash2"
    return "q2xl-dflash2-12g"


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


def tailored_catalog(
    card: dict | None,
    backend: str,
    models_dir: Path | None = None,
    vision: bool = False,
    spec_enabled: bool = True,
) -> list[dict]:
    """Return every preset annotated and ranked specifically for the detected GPU.

    Groups models into:
    - 'recommended': the single best default for this GPU (pre-selected before download)
    - 'tailored':    alternative models matched to this GPU's VRAM tier (or fast low-VRAM co-run options)
    - 'compact':     smaller-tier models that also fit with large spare VRAM
    - 'too_large':   presets that exceed this GPU's total VRAM (hidden by default in Setup)
    """
    mem_total = float(card.get("mem_total") or 0) if card else 0.0
    mem_free = card.get("mem_free") if card else None
    tier = gpu_vram_tier(mem_total if mem_total > 0 else None)
    default_id = recommended_preset(mem_total if mem_total > 0 else None, card=card)
    blackwell = is_blackwell(card)

    # Which presets belong directly in the primary GPU-tailored picker for each VRAM tier
    tier_primary: dict[str, tuple[str, ...]] = {
        "32gb": (
            ("nvfp4-dflash2-32g", "q8xl-dflash2-32g", "q4xl-dflash2-32g", "q4xl-dspark-32g", "iq3-dflash2")
            if blackwell
            else ("q4xl-dflash2-32g", "q8xl-dflash2-32g", "iq4nl-dflash2-24g", "q4xl-dspark-32g", "iq3-dflash2")
        ),
        "24gb": ("iq4xs-dflash2-24g", "iq4nl-dflash2-24g", "q4xl-dflash2-32g", "q4xl-dspark-32g", "iq3-dflash2"),
        "16gb": ("iq3-dflash2", "iq3-dflash2-q8", "iq3-dspark", "q3xl-ngram", "q2xl-dflash2-12g", "iq2-128k-dflash2"),
        "12gb": ("q2xl-dflash2-12g", "iq2-128k-dflash2"),
    }
    primary_list = tier_primary.get(tier, tier_primary["16gb"])
    engine_bytes = 660_000_000 if backend == "cuda" else 40_000_000

    items: list[dict] = []
    for preset_id, preset in PRESETS.items():
        req_keys = [preset["target"]]
        if spec_enabled and preset.get("drafter"):
            req_keys.append(preset["drafter"])
        if vision:
            req_keys.append("mmproj_f16")

        total_model_bytes = sum(ARTIFACTS[k]["bytes"] for k in req_keys)
        missing_bytes = 0
        installed = False
        if models_dir is not None:
            all_ok = True
            for k in req_keys:
                p = models_dir / ARTIFACTS[k]["local"]
                if p.is_file() and p.stat().st_size == ARTIFACTS[k]["bytes"]:
                    continue
                all_ok = False
                missing_bytes += ARTIFACTS[k]["bytes"]
            installed = all_ok
        else:
            missing_bytes = total_model_bytes

        ref_total_mib = mem_total * 0.94 if mem_total > 0 else 15200.0
        fit_gpu = fit_context(ref_total_mib, preset_id, vision=vision)
        fit_now = fit_context(float(mem_free), preset_id, vision=vision) if mem_free is not None else fit_gpu
        fits_gpu = fit_gpu is not None
        fits_now = fit_now is not None
        # Hide Blackwell-native NVFP4 from primary list on non-Blackwell GPUs unless user expands all
        if preset_id == default_id:
            group = "recommended"
        elif fits_gpu and preset_id in primary_list:
            group = "tailored"
        elif fits_gpu:
            group = "compact"
        else:
            group = "too_large"

        vram_est = fit_gpu["fixed_gib"] if fit_gpu else round(preset_weights_gib(preset_id, vision=vision), 2)
        items.append({
            "id": preset_id,
            "title": preset["title"],
            "label": preset["label"],
            "badge": "Default" if preset_id == default_id else preset["badge"],
            "role_badge": preset["badge"],
            "tier": preset["tier"],
            "group": group,
            "is_default": preset_id == default_id,
            "fits_gpu": fits_gpu,
            "fits_now": fits_now,
            "context_target": preset["context"],
            "context_fit_gpu": fit_gpu["context"] if fit_gpu else None,
            "context_fit_now": fit_now["context"] if fit_now else None,
            "kv_k": fit_gpu["kv_k"] if fit_gpu else preset["kv_k"],
            "kv_v": fit_gpu["kv_v"] if fit_gpu else preset["kv_v"],
            "vram_gib": vram_est,
            "download_gb": round((total_model_bytes + engine_bytes) / 1e9, 1),
            "model_gb": round(total_model_bytes / 1e9, 1),
            "missing_gb": round(missing_bytes / 1e9, 1),
            "installed": installed,
            "drafter_label": preset["drafter_label"] if spec_enabled else "speculative decoding off",
            "spec_type": preset["spec_type"] if spec_enabled else "none",
            "target_repo": ARTIFACTS[preset["target"]]["repo"],
            "note": preset["note"],
        })

    group_order = {"recommended": 0, "tailored": 1, "compact": 2, "too_large": 3}

    def sort_key(item: dict) -> tuple:
        g = group_order[item["group"]]
        idx = primary_list.index(item["id"]) if item["id"] in primary_list else 99
        return (g, idx, -item["model_gb"])

    items.sort(key=sort_key)
    return items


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
