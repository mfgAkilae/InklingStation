"""Settings, GPU-tailored model catalog (32 GB / 24 GB / 16 GB / 12 GB), VRAM budget model and path helpers."""

from __future__ import annotations

import ipaddress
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
# Optional second alias served from the same loaded weights for subagents (zero extra VRAM).
SUBAGENT_MODEL_ID = MODEL_ID + "-subagent"
MODEL_TITLE = "Inkling 2 Mini"
MODEL_SUBTITLE = "26.4B Looped MoE (5.4B eff.) · llama.cpp CUDA / Vulkan / ROCm"
CONFIG_NAME = "inkling-station.json"
OUTPUT_LIMIT = 32768
NATIVE_MAX_CONTEXT = 1_048_576  # Native inkling2_loop + DFlash2 GGUF context_length (NoPE global layers)
MIN_SUBAGENT_CONTEXT = 65536
CONTEXT_CHOICES: tuple[int, ...] = (
    0, 32768, 65536, 131072, 262144, 393216, 524288, 786432, NATIVE_MAX_CONTEXT,
)
KV_CACHE_CHOICES: tuple[str, ...] = (
    "auto",
    "q8_0/q4_0",
    "f8_e4m3/f8_e4m3",
    "f8_e4m3/nvfp4",
    "nvfp4/nvfp4",
    "q8_0/nvfp4",
    "q4_0/q4_0",
    "iq4_nl/iq4_nl",
    "q8_0/q8_0",
    "f16/f16",
)
DRAFT_SAMPLING_MODES: tuple[str, ...] = ("probabilistic", "greedy")
MAX_SLOTS = 4
MAX_DRAFT_TOKENS = 15
MAX_RAM_CACHE_GIB = 128
AGENT_IDS: tuple[str, ...] = ("t3code", "opencode", "pi", "deepseek", "copilot")
DEFAULT_AGENTS: tuple[str, ...] = ("t3code", "opencode", "pi")
LOCAL_HOST = "127.0.0.1"
ANY_HOST = "0.0.0.0"
KEY_FILE = "api-key"
API_KEY_PATTERN = re.compile(r"[A-Za-z0-9._~+/=-]{8,128}")

LLAMA_CPP_TAG = "b12910"
LLAMA_CPP_WIN_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip"
LLAMA_CPP_LINUX_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
LLAMA_CPP_WIN_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDART_ASSET = "cudart-llama-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_ASSET = f"llama-{LLAMA_CPP_TAG}-nvfp4kv-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_URL = (
    f"https://github.com/mfgAkilae/InklingStation/releases/download/v0.11.0/{LLAMA_CPP_WIN_CUDA_NVFP4_ASSET}"
)
LLAMA_CPP_LINUX_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
LLAMA_CPP_LINUX_CUDART_ASSET = f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"

GGML_ORG_REPO = "ggml-org/Inkling-2-Mini-GGUF"
GGML_ORG_REV = "0bdc580634ceac4c4d921f452777bf44228de9af"
TARGET_REPO = "unsloth/Inkling-2-Mini-GGUF"
TARGET_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
DFLASH2_REPO = "maternion/Inkling-2-Mini-DFlash2-GGUF"
DFLASH2_REV = "99bde2f1a9da85b636037de946040c4c98623f08"

# Verified Apache-2.0 community checkpoints (GGUF v3 header-verified: general.architecture=inkling2_loop,
# context_length=1048576, vocab=200058 -> 100% compatible with stock llama.cpp b12905 and DFlash2).
CYBER_REPO = "sergiogmn/Inkling-2-Mini-Cyber-GGUF"
CYBER_REV = "927509d8d084d9fd5db8fea347e66c67635c8ce5"
CYBER_SAIKO_REPO = "Saiko016/Inkling-2-Mini-Cyber-GGUF"
CYBER_SAIKO_REV = "58d09292184760210236ac121fa324e0f698f1b7"
UNBOUND_REPO = "nokeepai/Inkling-2-Mini-Unbound-GGUF"
UNBOUND_REV = "6b0dba38f61bee699689542ec2a9a82750f04341"
UNCENSORED_REPO = "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
UNCENSORED_REV = "08c8d66f208fc48bb0d801cd5374e38fc691cfd3"
MAINLINE_TARGET_REPOS: tuple[str, ...] = (
    GGML_ORG_REPO,
    CYBER_REPO,
    CYBER_SAIKO_REPO,
    UNBOUND_REPO,
    UNCENSORED_REPO,
)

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
    # ---- Verified Cybersecurity targets (Apache-2.0, mainline inkling2_loop, DFlash2 compatible) ----
    "target_cyber_iq4_nl": {
        "repo": CYBER_REPO,
        "rev": CYBER_REV,
        "remote": "Inkling-2-Mini-Cyber-IQ4_NL.gguf",
        "local": "Inkling-2-Mini-Cyber-IQ4_NL.gguf",
        "bytes": 17_627_940_768,
        "role": "target",
    },
    "target_cyber_iq3_xxs": {
        "repo": CYBER_SAIKO_REPO,
        "rev": CYBER_SAIKO_REV,
        "remote": "inkling-cyber-UD-IQ3_XXS.gguf",
        "local": "inkling-cyber-UD-IQ3_XXS.gguf",
        "bytes": 11_608_157_728,
        "role": "target",
    },
    "target_cyber_q2_k_xl": {
        "repo": CYBER_SAIKO_REPO,
        "rev": CYBER_SAIKO_REV,
        "remote": "inkling-cyber-UD-Q2_K_XL.gguf",
        "local": "inkling-cyber-UD-Q2_K_XL.gguf",
        "bytes": 9_068_744_224,
        "role": "target",
    },
    # ---- Verified Uncensored & Anti-Overthink targets (Apache-2.0, mainline inkling2_loop) ----
    "target_unbound_q4_k_m": {
        "repo": UNBOUND_REPO,
        "rev": UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
        "local": "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
        "bytes": 17_782_517_280,
        "role": "target",
    },
    "target_unbound_q6_k": {
        "repo": UNBOUND_REPO,
        "rev": UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf",
        "local": "Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf",
        "bytes": 23_640_831_648,
        "role": "target",
    },
    "target_unbound_iq3_m": {
        "repo": UNBOUND_REPO,
        "rev": UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf",
        "local": "Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf",
        "bytes": 13_258_938_528,
        "role": "target",
    },
    "target_uncensored_q4_k": {
        "repo": UNCENSORED_REPO,
        "rev": UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
        "local": "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
        "bytes": 16_525_559_776,
        "role": "target",
    },
    "target_uncensored_iq3_xxs": {
        "repo": UNCENSORED_REPO,
        "rev": UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf",
        "local": "Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf",
        "bytes": 12_659_263_456,
        "role": "target",
    },
    "target_uncensored_iq2_m": {
        "repo": UNCENSORED_REPO,
        "rev": UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
        "local": "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
        "bytes": 8_665_091_680,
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
    ("f8_e4m3", "f8_e4m3"): 16_384,
    ("q8_0", "q4_0"): 13_600,
    ("q8_0", "nvfp4"): 13_600,
    ("f8_e4m3", "nvfp4"): 13_000,
    ("q4_0", "q4_0"): 9_600,
    ("nvfp4", "nvfp4"): 9_600,
    ("iq4_nl", "iq4_nl"): 9_216,
}

# DFlash2 + FlashAttention compute-scratch scaling per token.
# Live RTX 5090 measurements on llama.cpp Turbo Master (CUDA 13.5.37 + Fused NVFP4/FP8 Blackwell MMA, ZERO f16_extra):
#   nvfp4/nvfp4     @ 262K ub1024 -> 23.1 GiB delta, 273.5 tok/s short / 5,567 pp @ 6K / 4,792 pp @ 46K / 155.8 tg @ 90K (20.54 ms/step)
#   nvfp4/nvfp4     @ 524K ub1024 -> 26.7 GiB delta, 262.0 tok/s short / 4,669 pp @ 46K / 152.7 tg @ 90K (zero paging!)
#   f8_e4m3/nvfp4   @ 262K ub1024 -> 24.1 GiB delta, 5,537 pp @ 6K / 4,654 pp @ 46K / 3,560 pp @ 90K (KLD 0.0157)
#   f8_e4m3/f8_e4m3 @ 262K ub1024 -> 24.9 GiB delta, 5,551 pp @ 6K / 4,594 pp @ 46K / 152.1 tg @ 90K (KLD 0.0124)
#   iq4_nl/iq4_nl   @ 524K -> 4.57 GiB KV + 0.16 GiB vec-FA compute (~9,600 B/tok)
DFLASH2_KV_BYTES_PER_TOKEN: dict[tuple[str, str], int] = {
    ("f16", "f16"): 8_200,
    ("q8_0", "q8_0"): 6_800,
    ("f8_e4m3", "f8_e4m3"): 1_400,
    ("q8_0", "q4_0"): 5_400,
    ("q8_0", "nvfp4"): 5_400,
    ("f8_e4m3", "nvfp4"): 1_200,
    ("q4_0", "q4_0"): 3_300,
    ("nvfp4", "nvfp4"): 1_000,
    ("iq4_nl", "iq4_nl"): 400,
}

RUNTIME_BASE_GIB = 1.25  # CUDA/Vulkan runtime + inkling2_loop compute buffer at b=2048 / ub=512
DRAFTER_RUNTIME_GIB = 0.25
EXTRA_SLOT_RUNTIME_GIB = 0.35  # Extra recurrent/SWA scratch per additional parallel slot (--kv-unified)
VISION_RUNTIME_GIB = 0.72  # mmproj-F16 (~0.60 GiB) + vision scratch
OS_HEADROOM_WIN_GIB = 0.85  # Keep safe Windows headroom to prevent WDDM shared-RAM paging
OS_HEADROOM_LINUX_GIB = 0.45

MIN_FIT_CONTEXT = 8192
FIT_STEP = 8192

PRESETS: dict[str, dict] = {
    # ---- RTX 5090 / 32 GB ----
    "nvfp4-dflash2-32g": {
        "title": "NVFP4 Official · Native Blackwell",
        "quant_badge": "NVFP4",
        "badge": "RTX 5090 Best",
        "label": "[32 GB] NVFP4 Official + DFlash2 Q8 (262K, RTX 5090 Default)",
        "tier": "32gb",
        "min_vram_gib": 24,
        "blackwell_preferred": True,
        "target": "target_nvfp4",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 (7 draft tokens · FP16 draft KV)",
        "spec_type": "draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "nvfp4",
        "kv_v": "nvfp4",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "max_seqs": 1,
        "variant": "NVFP4 + DFlash2 Q8",
        "quality_score": 5,
        "quality_label": "Near-Lossless (KLD 0.0029 · 97.6% BF16 match)",
        "speed_score": 5,
        "speed_label": "Fastest · 4-bit FP4 experts + DFlash2 Q8",
        "tagline": "Original checkpoint precision with native Blackwell FP4 experts and Q8_0 attention — virtually identical to BF16 at 4-bit memory speed.",
        "why_choose": (
            "Thinking Machines natively trained and released Inkling 2 Mini with NVFP4 routed experts in layers 0–19. "
            "This official ggml-org GGUF preserves those exact NVFP4 experts with zero re-quantization loss while keeping "
            "all attention, coda, and routing layers at Q8_0/F32 — achieving even lower KL divergence than Q8_0 (0.0029 vs 0.0030) "
            "while leaving ~9 GiB spare VRAM for full 262K context."
        ),
        "best_for": "Everyday high-speed agentic coding on RTX 5090 (Blackwell SM120) with full 262K context and maximum accuracy per byte.",
        "tradeoff": "Native FP4 hardware acceleration targets RTX 50-series Blackwell GPUs; non-Blackwell cards can use UD-Q4_K_XL or IQ4_NL instead.",
        "note": "Official ggml-org checkpoint preserving original NVFP4 experts + Q8_0 attention (KLD 0.0029 vs BF16). Best RTX 5090 default.",
    },
    "q8xl-dflash2-32g": {
        "title": "UD-Q8_K_XL · Reference 8-Bit",
        "quant_badge": "Q8_K_XL",
        "badge": "Max Precision",
        "label": "[32 GB] Q8_K_XL + DFlash2 BF16 (262K, Max Quality)",
        "tier": "32gb",
        "min_vram_gib": 28,
        "target": "target_q8_k_xl",
        "drafter": "dflash2_bf16",
        "drafter_label": "DFlash2 BF16 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q8_K_XL + DFlash2 BF16",
        "quality_score": 5,
        "quality_label": "Reference 8-Bit + Unquantized BF16 Drafter",
        "speed_score": 3,
        "speed_label": "Fast · 8-bit bandwidth + BF16 drafter",
        "tagline": "Full 8-bit dynamic weights paired with the unquantized BF16 DFlash2 reference drafter for maximum numerical fidelity.",
        "why_choose": (
            "Quantizes all expert and attention matrices to high-precision 8-bit (22.9 GB) and pairs them with the "
            "exact unquantized BF16 DFlash2 block-diffusion drafter (1.0 GB) so speculative draft acceptance stays at its theoretical ceiling. "
            "Works identically on any 32 GB GPU without relying on FP4 kernels."
        ),
        "best_for": "Hard architecture refactors, tricky debugging, or comparing 4-bit outputs against an 8-bit reference on 32 GB GPUs.",
        "tradeoff": "Uses ~28.5 GiB total VRAM at 262K (~3 GiB headroom) and reads ~30% more weight bytes per token than NVFP4 / Q4_K_XL.",
        "note": "Near-lossless 8-bit dynamic weights (22.9 GB) paired with the unquantized BF16 reference drafter for 32 GB GPUs.",
    },
    "q4xl-dflash2-32g": {
        "title": "UD-Q4_K_XL · Unsloth Dynamic 4-Bit",
        "quant_badge": "Q4_K_XL",
        "badge": "Universal 4-Bit",
        "label": "[24-32 GB] Q4_K_XL + DFlash2 Q8 (262K)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_q4_k_xl",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "High 4-Bit Dynamic (Unsloth selective precision)",
        "speed_score": 5,
        "speed_label": "Very Fast · Mature K-quant + DFlash2 Q8",
        "tagline": "Unsloth Dynamic 4-bit XL (selective 6/8-bit sensitive layers) + DFlash2 Q8 — proven fast across all 24–32 GB GPUs.",
        "why_choose": (
            "Uses Unsloth's selective Dynamic 2.0 quantization (Mainline_Support layout), keeping sensitive attention, "
            "router, and embedding layers at higher precision while compressing routed MoE experts to fast K-quant 4-bit. "
            "Paired with DFlash2 Q8 + zero-VRAM ngram-mod for rapid code edits."
        ),
        "best_for": "Universal high-speed coding on 32 GB non-Blackwell GPUs, or as a rock-solid K-quant alternative to NVFP4 on RTX 5090.",
        "tradeoff": "Re-quantized into K-quant rather than native NVFP4; slightly higher KL divergence than official NVFP4.",
        "note": "Unsloth Dynamic 4-bit XL (17.6 GB) + DFlash2 Q8 + ngram-mod. Great universal 4-bit choice for 24-32 GB NVIDIA & AMD GPUs.",
    },
    "q4xl-dspark-32g": {
        "short": "Q4_K_XL · DSpark",
        "title": "UD-Q4_K_XL · DSpark Drafter",
        "quant_badge": "DSpark",
        "badge": "Drafter A/B",
        "label": "[24-32 GB] Q4_K_XL + DSpark Q8 (262K, A/B)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_q4_k_xl",
        "drafter": "dspark_q8",
        "drafter_label": "DSpark Q8 + ngram-mod (5 draft tokens)",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q4_K_XL + DSpark Q8",
        "quality_score": 4,
        "quality_label": "High 4-Bit Dynamic (identical target to Q4_K_XL)",
        "speed_score": 4,
        "speed_label": "Fast · Lightweight Markov drafter",
        "tagline": "Same UD-Q4_K_XL weights paired with the mainline DSpark Markov drafter instead of DFlash2 for A/B speed testing.",
        "why_choose": (
            "DSpark uses a tiny single-step Markov prediction head (504 MB) instead of DFlash2's 5-layer block-diffusion network. "
            "It has lower draft latency per step and stacks with ngram-mod — useful for benchmarking which drafter wins on your exact prompts."
        ),
        "best_for": "A/B benchmarking DSpark vs DFlash2 (reuses UD-Q4_K_XL if already downloaded — only downloads the 0.5 GB DSpark file).",
        "tradeoff": "Typically accepts fewer tokens per round than DFlash2 on fresh code generation (up to 5 vs 7 draft tokens).",
        "note": "Mainline DSpark Markov drafter + ngram-mod for A/B speed comparisons against DFlash2 on 24-32 GB GPUs.",
    },
    # ---- 24 GB (RTX 4090 / RTX 3090 / RX 7900 XTX) ----
    "iq4xs-dflash2-24g": {
        "title": "UD-IQ4_XS · 24 GB Full Context",
        "quant_badge": "IQ4_XS",
        "badge": "24 GB Sweet Spot",
        "label": "[24 GB] IQ4_XS + DFlash2 Q8 (262K, 24 GB Default)",
        "tier": "24gb",
        "min_vram_gib": 20,
        "target": "target_iq4_xs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ4_XS + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "Strong 4-Bit Dynamic (compact experts)",
        "speed_score": 5,
        "speed_label": "Very Fast · Smallest 4-bit footprint + DFlash2 Q8",
        "tagline": "Compact 15.7 GB 4-bit target engineered so 24 GB GPUs (RTX 4090/3090, RX 7900 XTX) keep full 262K context + DFlash2 Q8.",
        "why_choose": (
            "Saves nearly 2 GB compared to Q4_K_XL while keeping full 4-bit quality on MoE experts and higher precision on attention. "
            "Combined with q8_0/q4_0 KV cache, the entire 262K context fits cleanly inside 24 GB without Windows GPU paging."
        ),
        "best_for": "24 GB cards (RTX 4090, RTX 3090, RX 7900 XTX) that want 4-bit coding accuracy AND maximum 262K repository context.",
        "tradeoff": "Slightly more compressed than Q4_K_XL / IQ4_NL in exchange for ~2 GiB extra context headroom.",
        "note": "Compact 4-bit dynamic quant (15.7 GB) leaving room for full 262K context + DFlash2 Q8 on 24 GB GPUs (RTX 4090/3090, RX 7900 XTX).",
    },
    "iq4nl-dflash2-24g": {
        "title": "IQ4_NL Official · imatrix 4-Bit",
        "quant_badge": "IQ4_NL",
        "badge": "Official imatrix",
        "label": "[24 GB] IQ4_NL Official + DFlash2 Q8 (192K)",
        "tier": "24gb",
        "min_vram_gib": 22,
        "target": "target_iq4_nl",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 196608,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "IQ4_NL + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "High Official imatrix (KLD 0.0095 · 95.5% match)",
        "speed_score": 4,
        "speed_label": "Very Fast · Non-linear 4-bit + DFlash2 Q8",
        "tagline": "Official ggml-org imatrix-calibrated 4-bit experts with Q8_0 attention/coda — great for non-Blackwell 24–32 GB GPUs.",
        "why_choose": (
            "Published directly by ggml-org using bartowski v6 imatrix calibration rendered through Inkling's native chat template. "
            "Keeps all non-expert matrices at Q8_0 and loop controllers at F32 for clean long-context reasoning."
        ),
        "best_for": "RTX 4090, RTX 3090, and AMD RX 7900 XTX users who prefer official ggml-org imatrix weights over Unsloth quants.",
        "tradeoff": "At 17.6 GB on a 24 GB GPU, context caps around ~192K (still fits full 262K on 32 GB).",
        "note": "Official ggml-org imatrix-calibrated 4-bit experts with Q8_0 attention/coda (17.6 GB) for non-Blackwell 24-32 GB GPUs.",
    },
    # ---- RX 6800 XT / 16 GB ----
    "iq3-dflash2": {
        "title": "UD-IQ3_XXS · 16 GB Speed Sweet Spot",
        "quant_badge": "IQ3_XXS",
        "badge": "16 GB Best / Co-Run",
        "label": "[16 GB] IQ3_XXS + DFlash2 Q4 (64K, RX 6800 XT Default)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 65536,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2",
        "quality_score": 3,
        "quality_label": "Balanced 3-Bit Dynamic (sensitive layers higher)",
        "speed_score": 5,
        "speed_label": "Fastest on 16 GB · 3-bit bandwidth + DFlash2 Q4",
        "tagline": "11.7 GB 3-bit dynamic target + tiny 300 MB DFlash2 Q4 + ngram-mod — fits 64K context cleanly on RX 6800 XT (16 GB).",
        "why_choose": (
            "Designed for 16 GB GPUs (AMD RX 6800 XT, RTX 4080/5080) where 4-bit models exceed VRAM. "
            "Keeps model + drafter + 64K KV cache + Windows desktop headroom completely inside 16 GB so Vulkan/CUDA stays at full speed with zero paging. "
            "Also works as a fast ~13 GiB low-VRAM co-run option on 32 GB GPUs."
        ),
        "best_for": "AMD RX 6800 XT (16 GB) primary daily coding, or running alongside heavy GPU apps on larger cards.",
        "tradeoff": "3-bit expert compression trades a small amount of nuance compared to NVFP4 / Q4_K_XL in exchange for fitting in 16 GB.",
        "note": "16 GB sweet spot (RX 6800 XT, RTX 4080/5080): 11.7 GB 3-bit target + DFlash2 Q4 + ngram-mod, up to 64K context.",
    },
    "iq3-dflash2-q8": {
        "short": "IQ3 + Q8 Draft",
        "title": "UD-IQ3_XXS · Q8_0 Drafter",
        "quant_badge": "IQ3 + Q8 Draft",
        "badge": "Higher Acceptance",
        "label": "[16 GB] IQ3_XXS + DFlash2 Q8 (48K)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DFlash2 Q8",
        "quality_score": 3,
        "quality_label": "Balanced 3-Bit + Near-Lossless Q8 Drafter",
        "speed_score": 5,
        "speed_label": "Very Fast · Higher draft acceptance rate",
        "tagline": "Pairs UD-IQ3_XXS with the near-lossless Q8_0 DFlash2 drafter (+238 MB) for more accepted tokens per round in 16 GB.",
        "why_choose": (
            "If your coding sessions stay under 48K tokens, spending 238 MB of extra VRAM on the Q8_0 DFlash2 drafter "
            "improves token prediction alignment with the target model, boosting average tokens accepted per round."
        ),
        "best_for": "16 GB GPUs focused on peak decode speed for typical 8K–48K coding sessions.",
        "tradeoff": "48K target context instead of 64K on a 16 GB GPU to preserve safe Windows VRAM headroom.",
        "note": "Upgrades the drafter to near-lossless Q8_0 (538 MB) for higher draft acceptance inside 16 GB VRAM.",
    },
    "iq3-dspark": {
        "short": "IQ3 · DSpark",
        "title": "UD-IQ3_XXS · DSpark Drafter",
        "quant_badge": "IQ3 + DSpark",
        "badge": "Drafter A/B",
        "label": "[16 GB] IQ3_XXS + DSpark Q8 (48K, A/B)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_iq3_xxs",
        "drafter": "dspark_q8",
        "drafter_label": "DSpark Q8 + ngram-mod (5 draft tokens)",
        "spec_type": "ngram-mod,draft-dspark",
        "draft_n_max": 5,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ3_XXS + DSpark",
        "quality_score": 3,
        "quality_label": "Balanced 3-Bit + Markov Drafter",
        "speed_score": 4,
        "speed_label": "Fast · Low-overhead Markov drafting",
        "tagline": "Swaps DFlash2 for the mainline DSpark Markov drafter on 16 GB GPUs for direct A/B speed benchmarking.",
        "why_choose": (
            "Some Vulkan drivers run DSpark's simple linear head faster per draft step than DFlash2's 5 attention layers. "
            "Reuses UD-IQ3_XXS if already downloaded so you can compare both drafters with only a 504 MB download."
        ),
        "best_for": "Testing whether DSpark or DFlash2 achieves higher tok/s on your specific AMD Vulkan / ROCm driver.",
        "tradeoff": "Shorter max draft length (5 vs 7 tokens) and slightly lower acceptance on novel code than DFlash2.",
        "note": "Mainline DSpark Markov drafter + ngram-mod for A/B comparison against DFlash2 on 16 GB GPUs.",
    },
    "q3xl-ngram": {
        "title": "UD-Q3_K_XL · Highest 3-Bit Quality",
        "quant_badge": "Q3_K_XL",
        "badge": "Max 16 GB Quality",
        "label": "[16 GB] Q3_K_XL + ngram-mod (32K, Max 3-Bit)",
        "tier": "16gb",
        "min_vram_gib": 15,
        "target": "target_q3_k_xl",
        "drafter": None,
        "drafter_label": "ngram-mod only (0 MB extra VRAM)",
        "spec_type": "ngram-mod",
        "draft_n_max": 16,
        "context": 32768,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q3_K_XL + ngram",
        "quality_score": 4,
        "quality_label": "Best 3-Bit Precision (13.6 GB XL quant)",
        "speed_score": 3,
        "speed_label": "Fast on edits · Zero-VRAM ngram-mod",
        "tagline": "Devotes the full 16 GB VRAM budget to the highest-precision 3-bit XL weights (13.6 GB), using zero-VRAM ngram-mod.",
        "why_choose": (
            "Drops the neural drafter to give +2 GB more weight precision inside 16 GB VRAM, getting noticeably closer to 4-bit code reasoning. "
            "Still runs prompt n-gram speculative decoding (ngram-mod, up to 16 tokens) at zero VRAM cost, which accelerates file edits and refactors."
        ),
        "best_for": "16 GB GPU users who prioritize maximum coding accuracy over peak greenfield decode speed.",
        "tradeoff": "Smaller context window (32K on 16 GB) and slower on brand-new code than DFlash2 presets.",
        "note": "Highest 3-bit precision in 16 GB (13.6 GB target) using zero-VRAM prompt n-gram drafting for fast code edits.",
    },
    # ---- 12 GB GPUs (RTX 3080 Ti / 4070 / RX 6700 XT) & 16 GB Long-Context ----
    "q2xl-dflash2-12g": {
        "title": "UD-Q2_K_XL · 12 GB Default / 16 GB 128K",
        "quant_badge": "Q2_K_XL",
        "badge": "12 GB Best / 128K",
        "label": "[12-16 GB] Q2_K_XL + DFlash2 Q4 (64-128K, 12 GB Default)",
        "tier": "12gb",
        "min_vram_gib": 11,
        "target": "target_q2_k_xl",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-Q2_K_XL + DFlash2 Q4",
        "quality_score": 2,
        "quality_label": "Best 2-Bit Dynamic XL (attention kept higher)",
        "speed_score": 5,
        "speed_label": "Ultra-Fast · 9.1 GB footprint + DFlash2 Q4",
        "tagline": "Best-in-class 9.1 GB 2-bit XL quant: fits 12 GB GPUs (RTX 3080 Ti) completely in VRAM, or unlocks 128K + Vision on 16 GB.",
        "why_choose": (
            "Unsloth's Dynamic XL keeps attention and critical layers well above 2-bit while shrinking MoE experts to 9.1 GB total. "
            "Lets 12 GB cards run Inkling 2 Mini fully on-GPU with DFlash2 acceleration, and gives 16 GB cards room for 128K context + Vision."
        ),
        "best_for": "12 GB GPUs (RTX 3080 Ti, RTX 4070, RX 6700 XT) or 16 GB GPUs needing 128K context and optional --vision.",
        "tradeoff": "2-bit MoE compression is noticeably weaker than 3-bit / 4-bit on complex multi-file reasoning.",
        "note": "Best 2-bit XL quality (9.1 GB): default for 12 GB GPUs (~64K on RTX 3080 Ti), or 128K + Vision on 16 GB GPUs.",
    },
    "iq2-128k-dflash2": {
        "title": "UD-IQ2_XXS · Ultra-Compact 8.5 GB",
        "quant_badge": "IQ2_XXS",
        "badge": "Smallest Footprint",
        "label": "[12-16 GB] IQ2_XXS + DFlash2 Q8 (128K, Compact)",
        "tier": "12gb",
        "min_vram_gib": 10,
        "target": "target_iq2_xxs",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "UD-IQ2_XXS + DFlash2",
        "quality_score": 2,
        "quality_label": "Ultra-Compact 2-Bit (max VRAM headroom)",
        "speed_score": 5,
        "speed_label": "Ultra-Fast · Smallest 8.5 GB target + DFlash2 Q8",
        "tagline": "Smallest verified Inkling 2 Mini checkpoint (8.5 GB) — maximum context window on 12 GB cards or heavy multitasking on 16 GB.",
        "why_choose": (
            "Saves another 650 MB over Q2_K_XL so even a 12 GB GPU with desktop apps open can fit 48K–64K context + Q8 DFlash2 drafter "
            "without spilling to system RAM."
        ),
        "best_for": "Tight 12 GB VRAM budgets or running 128K + Vision alongside browsers/IDEs on 16 GB cards.",
        "tradeoff": "Most aggressive quantization in the catalog — choose Q2_K_XL or IQ3_XXS whenever VRAM allows.",
        "note": "Ultra-compact 8.5 GB target: maximum context headroom on 12 GB cards or 128K + Vision alongside heavy apps on 16 GB.",
    },
    # ---- Cybersecurity (Authorized Security Research, Red-Team & Detection Engineering) ----
    "cyber-iq4nl-32g": {
        "category": "cybersecurity",
        "tone": "warn",
        "short": "Cyber IQ4_NL",
        "title": "Cyber IQ4_NL · Security & Red-Team",
        "quant_badge": "CYBER IQ4",
        "badge": "Cybersecurity · Red-Team",
        "label": "[24-32 GB] Cyber IQ4_NL + DFlash2 Q8 (262K, Security)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_cyber_iq4_nl",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Cyber IQ4_NL + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "4-Bit imatrix (99.9935% base weights intact)",
        "speed_score": 5,
        "speed_label": "Very Fast · Full DFlash2 Q8 compatibility",
        "tagline": "Surgical 0.0065% weight edit for authorized security research, vulnerability analysis, exploit PoCs, and detection engineering.",
        "why_choose": (
            "Built from sergiogmn/Inkling-2-Mini-Cyber-GGUF (Apache-2.0): modifies only 20 of 704 tensors "
            "(self_attn.o_proj in layers 4–23, 0.0065% of parameters) on top of the official ggml-org IQ4_NL layout. "
            "Because 99.9935% of weights stay untouched, coding accuracy and DFlash2 Q8 speculative draft acceptance remain near stock."
        ),
        "best_for": "Authorized penetration testing, CTF challenges, reverse engineering, CVE reproduction, and purple/blue-team detection rules on 24–32 GB GPUs.",
        "tradeoff": "Non-linear 4-bit IQ4_NL quant (17.6 GB); fits full 262K on 32 GB GPUs and ~160–192K on 24 GB GPUs (or 262K with 4-bit KV).",
        "note": "Surgical Inkling-2-Mini-Cyber IQ4_NL (17.6 GB) + DFlash2 Q8 for authorized security research & red-team engineering on 24–32 GB GPUs.",
    },
    "cyber-iq3-16g": {
        "category": "cybersecurity",
        "tone": "warn",
        "short": "Cyber IQ3_XXS",
        "title": "Cyber UD-IQ3_XXS · 16 GB Security",
        "quant_badge": "CYBER IQ3",
        "badge": "Cybersecurity · 16 GB",
        "label": "[16 GB] Cyber IQ3_XXS + DFlash2 Q4 (64K, Security)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_cyber_iq3_xxs",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 65536,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Cyber UD-IQ3_XXS + DFlash2 Q4",
        "quality_score": 3,
        "quality_label": "Balanced 3-Bit Dynamic (Cybersecurity fine-tune)",
        "speed_score": 5,
        "speed_label": "Fastest on 16 GB · 3-bit bandwidth + DFlash2 Q4",
        "tagline": "11.6 GB 3-bit dynamic Cybersecurity Inkling 2 Mini paired with DFlash2 Q4 — fits 64K context cleanly on 16 GB GPUs.",
        "why_choose": (
            "Quantizes the Inkling-2-Mini-Cyber checkpoint using Unsloth Dynamic 3-bit precision (Saiko016/Inkling-2-Mini-Cyber-GGUF, Apache-2.0) "
            "so 16 GB GPUs like AMD RX 6800 XT and RTX 4080/5080 keep full DFlash2 acceleration and 64K context completely in VRAM."
        ),
        "best_for": "Security auditing, CTF solving, malware analysis, and exploit triage on 16 GB GPUs (RX 6800 XT, RTX 4080/5080).",
        "tradeoff": "3-bit expert quantization trades a little nuance compared to Cyber IQ4_NL in exchange for fitting comfortably inside 16 GB.",
        "note": "16 GB Cybersecurity build (11.6 GB UD-IQ3_XXS + DFlash2 Q4, 64K context) for RX 6800 XT & 16 GB GPUs.",
    },
    "cyber-q2xl-12g": {
        "category": "cybersecurity",
        "tone": "warn",
        "short": "Cyber Q2_K_XL",
        "title": "Cyber UD-Q2_K_XL · 12 GB Security",
        "quant_badge": "CYBER Q2",
        "badge": "Cybersecurity · 12 GB",
        "label": "[12-16 GB] Cyber Q2_K_XL + DFlash2 Q4 (64-128K, Security)",
        "tier": "12gb",
        "min_vram_gib": 11,
        "target": "target_cyber_q2_k_xl",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q4_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Cyber UD-Q2_K_XL + DFlash2 Q4",
        "quality_score": 2,
        "quality_label": "Compact 2-Bit Dynamic XL (Cybersecurity)",
        "speed_score": 5,
        "speed_label": "Ultra-Fast · 9.1 GB footprint + DFlash2 Q4",
        "tagline": "Compact 9.1 GB 2-bit XL Cybersecurity build that runs fully in VRAM on 12 GB GPUs (RTX 3080 Ti / 4070) or 128K on 16 GB.",
        "why_choose": (
            "Brings Inkling-2-Mini-Cyber (Apache-2.0) down to 9.1 GB while preserving higher precision on attention and routing layers, "
            "keeping full DFlash2 Q4 speculative decoding on 12 GB cards without spilling to system RAM."
        ),
        "best_for": "Authorized security research and CTF workflows on 12 GB GPUs (RTX 3080 Ti, RTX 4070) or long 128K log triage on 16 GB cards.",
        "tradeoff": "2-bit MoE compression is less precise than Cyber IQ3_XXS or Cyber IQ4_NL on complex binary analysis.",
        "note": "Compact 9.1 GB Cybersecurity build for 12 GB GPUs (~64K) or 128K context on 16 GB GPUs.",
    },
    # ---- Uncensored & Anti-Overthink (Abliterated / Unbound) ----
    "unbound-q4km-32g": {
        "category": "uncensored",
        "tone": "accent",
        "short": "Unbound v3.1 Q4",
        "title": "Unbound v3.1 Q4_K_M · Uncensored + Prime",
        "quant_badge": "UNBOUND Q4",
        "badge": "Uncensored · Fast Think",
        "label": "[24-32 GB] Unbound v3.1 Q4_K_M + DFlash2 Q8 (262K, Anti-Overthink)",
        "tier": "32gb",
        "min_vram_gib": 22,
        "target": "target_unbound_q4_k_m",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Unbound v3.1 Q4_K_M + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "Strong 4-Bit (Abliterated + Prime anti-overthink)",
        "speed_score": 5,
        "speed_label": "Very Fast · Shorter thinking loops + DFlash2 Q8",
        "tagline": "Conversation-aware uncensored Inkling 2 Mini v3.1 with the Prime add-on that curbs runaway thinking loops and acts faster.",
        "why_choose": (
            "From nokeepai/Inkling-2-Mini-Unbound-GGUF v3.1 (Apache-2.0, 328K+ downloads): combines conversation-aware abliteration "
            "with the Prime add-on trained to reduce redundant chain-of-thought rambling — cutting wall-clock reasoning time while remaining "
            "100% compatible with stock llama.cpp b12905 and DFlash2 Q8."
        ),
        "best_for": "Uncensored coding, security, and research workflows on 24–32 GB GPUs where you also want shorter, snappier reasoning traces.",
        "tradeoff": "At 17.8 GB, fits full 262K on 32 GB GPUs and ~160K on 24 GB GPUs (use 4-bit KV for 262K on 24 GB or 512K on 32 GB).",
        "note": "Unbound v3.1 Q4_K_M (17.8 GB, uncensored + Prime anti-overthink) + DFlash2 Q8 for 24–32 GB GPUs.",
    },
    "uncensored-q4k-32g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Uncensored AD-Q4",
        "title": "Uncensored AD-Q4_K · Adaptive 4-Bit",
        "quant_badge": "UNCENS Q4",
        "badge": "Uncensored · Compact 4-Bit",
        "label": "[24-32 GB] Uncensored AD-Q4_K + DFlash2 Q8 (262K)",
        "tier": "24gb",
        "min_vram_gib": 20,
        "target": "target_uncensored_q4_k",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Uncensored AD-Q4_K + DFlash2 Q8",
        "quality_score": 4,
        "quality_label": "High 4-Bit Adaptive Dynamic (1.76M+ downloads)",
        "speed_score": 5,
        "speed_label": "Very Fast · Compact 16.5 GB + DFlash2 Q8",
        "tagline": "Popular AtomicChat uncensored Inkling 2 Mini in a compact 16.5 GB Adaptive-Dynamic 4-bit quant — extra VRAM room for 262K–512K.",
        "why_choose": (
            "From AtomicChat/Inkling-2-Mini-Uncensored-GGUF (Apache-2.0, 1.76M+ downloads): pre-merged uncensored weights using "
            "Adaptive-Dynamic (AD) 4-bit quantization. Saves ~1.2 GB vs standard Q4_K_M, giving 24 GB GPUs ~224–262K context "
            "and 32 GB GPUs extra headroom for 512K context or multi-slot subagents."
        ),
        "best_for": "Uncensored daily coding and creative/technical tasks on 24–32 GB GPUs with maximum 4-bit context headroom.",
        "tradeoff": "Retains base Inkling 2 Mini's standard thinking verbosity (choose Unbound v3.1 if you also want the Prime anti-overthink add-on).",
        "note": "AtomicChat Uncensored AD-Q4_K (16.5 GB) + DFlash2 Q8 — compact 4-bit uncensored build for 24–32 GB GPUs.",
    },
    "unbound-q6k-32g": {
        "category": "uncensored",
        "tone": "good",
        "short": "Unbound v3.1 Q6_K",
        "title": "Unbound v3.1 Q6_K · High Precision",
        "quant_badge": "UNBOUND Q6",
        "badge": "Uncensored · High Precision",
        "label": "[32 GB] Unbound v3.1 Q6_K + DFlash2 Q8 (262K, High Precision)",
        "tier": "32gb",
        "min_vram_gib": 28,
        "target": "target_unbound_q6_k",
        "drafter": "dflash2_q8",
        "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Unbound v3.1 Q6_K + DFlash2 Q8",
        "quality_score": 5,
        "quality_label": "Near-Lossless 6-Bit + Prime anti-overthink",
        "speed_score": 4,
        "speed_label": "Fast · 6-bit precision + shorter thinking + DFlash2 Q8",
        "tagline": "Highest-precision uncensored build on 32 GB GPUs: near-lossless 6-bit Unbound v3.1 weights with the Prime anti-overthink add-on.",
        "why_choose": (
            "From nokeepai/Inkling-2-Mini-Unbound-GGUF v3.1 (Apache-2.0): upgrades routed experts and attention matrices to 6-bit (23.6 GB) "
            "for sharper code, cleaner long prose, and minimal quantization drift while keeping the Prime anti-overthink speed-up and full 262K context on RTX 5090."
        ),
        "best_for": "Complex refactors, security research, and long technical writing on 32 GB GPUs where you want maximum uncensored precision.",
        "tradeoff": "23.6 GB weights (~28.7 GiB total VRAM at 262K with q8_0/q4_0 KV; use q4_0/q4_0 KV for extra headroom).",
        "note": "Near-lossless 6-bit Unbound v3.1 (23.6 GB, uncensored + Prime anti-overthink) + DFlash2 Q8 for 32 GB GPUs.",
    },
    "uncensored-iq3-16g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Uncensored IQ3",
        "title": "Uncensored AD-IQ3_XXS · 16 GB DFlash2",
        "quant_badge": "UNCENS IQ3",
        "badge": "Uncensored · 16 GB",
        "label": "[16 GB] Uncensored IQ3_XXS + DFlash2 Q4 (48K)",
        "tier": "16gb",
        "min_vram_gib": 14,
        "target": "target_uncensored_iq3_xxs",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Uncensored AD-IQ3_XXS + DFlash2 Q4",
        "quality_score": 3,
        "quality_label": "Balanced 3-Bit Adaptive Dynamic (Uncensored)",
        "speed_score": 5,
        "speed_label": "Very Fast · 3-bit bandwidth + DFlash2 Q4",
        "tagline": "12.7 GB AtomicChat uncensored 3-bit build with DFlash2 Q4 acceleration — stays completely in VRAM on 16 GB GPUs.",
        "why_choose": (
            "Combines AtomicChat's uncensored Adaptive-Dynamic 3-bit weights (12.7 GB) with the lightweight 300 MB DFlash2 Q4 drafter "
            "so 16 GB GPUs (RX 6800 XT, RTX 4080/5080) get fast speculative decoding and ~40–48K context (or 64K with 4-bit KV)."
        ),
        "best_for": "16 GB GPUs that want uncensored Inkling 2 Mini with full DFlash2 speculative decoding speed.",
        "tradeoff": "Slightly larger than stock UD-IQ3_XXS (+1.0 GB), leaving ~40–48K context with q8_0/q4_0 KV on Windows 16 GB.",
        "note": "AtomicChat Uncensored AD-IQ3_XXS (12.7 GB) + DFlash2 Q4 for 16 GB GPUs (~40–48K context).",
    },
    "unbound-iq3m-16g": {
        "category": "uncensored",
        "tone": "accent",
        "short": "Unbound v3.1 IQ3",
        "title": "Unbound v3.1 IQ3_M · 16 GB Anti-Overthink",
        "quant_badge": "UNBOUND IQ3",
        "badge": "Uncensored · Fast Think",
        "label": "[16 GB] Unbound v3.1 IQ3_M + ngram-mod (48K, Anti-Overthink)",
        "tier": "16gb",
        "min_vram_gib": 15,
        "target": "target_unbound_iq3_m",
        "drafter": None,
        "drafter_label": "ngram-mod only (0 MB extra VRAM)",
        "spec_type": "ngram-mod",
        "draft_n_max": 16,
        "context": 49152,
        "kv_k": "q8_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Unbound v3.1 IQ3_M + ngram",
        "quality_score": 4,
        "quality_label": "Higher 3-Bit IQ3_M + Prime anti-overthink",
        "speed_score": 4,
        "speed_label": "Snappy · Shorter thinking + zero-VRAM ngram-mod",
        "tagline": "Higher-precision 13.3 GB Unbound v3.1 (uncensored + Prime anti-overthink) for 16 GB GPUs using zero-VRAM ngram-mod.",
        "why_choose": (
            "Allocates the full 16 GB VRAM budget to Unbound v3.1's higher-precision IQ3_M weights (13.3 GB) while benefiting from "
            "the Prime add-on's shorter reasoning chains and zero-VRAM ngram-mod acceleration on code edits."
        ),
        "best_for": "16 GB GPUs wanting maximum 3-bit uncensored quality and reduced thinking verbosity without hitting VRAM limits.",
        "tradeoff": "Uses prompt ngram-mod instead of DFlash2 to keep 48K context comfortably inside 16 GB VRAM.",
        "note": "Unbound v3.1 IQ3_M (13.3 GB, uncensored + Prime anti-overthink) + zero-VRAM ngram-mod for 16 GB GPUs.",
    },
    "uncensored-iq2-12g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Uncensored IQ2",
        "title": "Uncensored AD-IQ2_M · 12 GB Compact",
        "quant_badge": "UNCENS IQ2",
        "badge": "Uncensored · 12 GB",
        "label": "[12-16 GB] Uncensored AD-IQ2_M + DFlash2 Q4 (64-128K)",
        "tier": "12gb",
        "min_vram_gib": 10,
        "target": "target_uncensored_iq2_m",
        "drafter": "dflash2_q4",
        "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)",
        "spec_type": "ngram-mod,draft-dflash2",
        "draft_n_max": 7,
        "context": 131072,
        "kv_k": "q4_0",
        "kv_v": "q4_0",
        "batch_size": 2048,
        "ubatch_size": 512,
        "max_seqs": 1,
        "variant": "Uncensored AD-IQ2_M + DFlash2 Q4",
        "quality_score": 2,
        "quality_label": "Compact 2-Bit Adaptive Dynamic (Uncensored)",
        "speed_score": 5,
        "speed_label": "Ultra-Fast · 8.7 GB footprint + DFlash2 Q4",
        "tagline": "Compact 8.7 GB uncensored Inkling 2 Mini with DFlash2 Q4 — fits 12 GB GPUs (RTX 3080 Ti) or unlocks 128K on 16 GB.",
        "why_choose": (
            "AtomicChat's smallest Adaptive-Dynamic 2-bit build (8.7 GB) leaves plenty of spare VRAM on 12 GB GPUs for DFlash2 Q4 "
            "speculative decoding and 48K–64K context, or full 128K + Vision on 16 GB cards."
        ),
        "best_for": "Uncensored local inference on 12 GB GPUs (RTX 3080 Ti, RTX 4070) or 128K long-context sessions on 16 GB GPUs.",
        "tradeoff": "2-bit quantization loses some multi-file coding sharpness compared to 3-bit and 4-bit builds.",
        "note": "Compact 8.7 GB AtomicChat Uncensored AD-IQ2_M + DFlash2 Q4 for 12 GB GPUs (~48–64K) or 128K on 16 GB.",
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


def effective_batch_sizes(preset_name: str, context: int) -> tuple[int, int]:
    """Return (batch_size, ubatch_size), stepping ub=1024 -> 512 above 524K to free ~1.75 GiB for huge contexts."""
    preset = PRESETS[preset_name]
    b = int(preset.get("batch_size") or 2048)
    ub = int(preset.get("ubatch_size") or 512)
    if context > 524_288 and ub > 512:
        return min(b, 2048), 512
    return b, ub


def preset_weights_gib(preset_name: str, vision: bool = False, context: int | None = None) -> float:
    """Total fixed VRAM footprint (target + drafter + runtime + ubatch scratch + optional vision) in GiB."""
    preset = PRESETS[preset_name]
    total_bytes = ARTIFACTS[preset["target"]]["bytes"]
    runtime = RUNTIME_BASE_GIB
    _, ub = effective_batch_sizes(preset_name, context if context is not None else int(preset["context"]))
    if ub > 512:
        # Measured on RTX 5090 inkling2_loop: ub=1024 adds ~1.75 GiB compute scratch vs ub=512
        runtime += 1.75 * ((ub - 512) / 512.0)
    if preset.get("drafter"):
        total_bytes += ARTIFACTS[preset["drafter"]]["bytes"]
        runtime += DRAFTER_RUNTIME_GIB
    if vision:
        runtime += VISION_RUNTIME_GIB
    return total_bytes / (1024 ** 3) + runtime


def _has_dflash2(preset_name: str) -> bool:
    spec = PRESETS[preset_name].get("spec_type") or ""
    return "dflash" in spec.lower()


def parse_kv_cache(kv_cache: str, preset_name: str) -> tuple[str, str]:
    """Resolve 'auto' or 'q8_0/q4_0' into a (kv_k, kv_v) tuple."""
    if kv_cache and kv_cache != "auto" and "/" in kv_cache:
        k, v = kv_cache.split("/", 1)
        if (k, v) in KV_BYTES_PER_TOKEN:
            return k, v
    preset = PRESETS[preset_name]
    return preset["kv_k"], preset["kv_v"]


def draft_kv_types(kv_k: str, kv_v: str, spec_type: str = "") -> tuple[str, str]:
    """Resolve compatible KV types for the speculative draft model.

    DFlash2's local KV cache is tiny (~14-27 MiB, ~1 MiB delta vs 4-bit), while keeping it at
    unquantized f16 avoids acceptance drops (+26.8% measured on code edits vs nvfp4 draft KV),
    avoids f8_e4m3 rejection on architecture 'dflash', and avoids iq4_nl draft slowdown.
    """
    if "dflash" in (spec_type or "").lower():
        return "f16", "f16"
    return kv_k, kv_v


def compute_subagent_context(pool_context: int, slots: int, main_first: bool) -> tuple[int, bool]:
    """Subagent context budget when 'main session first' is active with >= 2 unified slots.

    Returns (subagent_context, fits_beside_full_main).
    """
    if not main_first or slots <= 1 or pool_context <= 0:
        return 0, False
    # Unified KV pool shares pool_context across active slots. Advertise half the pool (rounded
    # to 8K, at least 64K, capped at 256K unless pool > 512K) so subagents leave room for the main session.
    half = (pool_context // 2 // FIT_STEP) * FIT_STEP
    sub_ctx = min(pool_context, max(MIN_SUBAGENT_CONTEXT, half))
    fits = pool_context >= MIN_SUBAGENT_CONTEXT * 2
    return sub_ctx, fits


def kv_bytes_per_token(kv_k: str, kv_v: str, *, dflash2: bool = False) -> int:
    base = KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 17_600)
    if dflash2:
        base += DFLASH2_KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 6_800)
    return base


def estimate_kv_gib(context: int, kv_k: str, kv_v: str, max_seqs: int = 1, *, dflash2: bool = False, unified: bool = True) -> float:
    bpt = kv_bytes_per_token(kv_k, kv_v, dflash2=dflash2)
    mult = 1 if unified else max(1, max_seqs)
    return (context * mult * bpt) / (1024 ** 3)


def fit_context(
    free_mib: float,
    preset_name: str,
    max_context: int | None = None,
    vision: bool = False,
    os_headroom_gib: float | None = None,
    kv_override: tuple[str, str] | None = None,
    slots: int = 1,
    spec_enabled: bool = True,
) -> dict | None:
    """Compute the largest safe context window without triggering OS GPU paging."""
    preset = PRESETS[preset_name]
    target_ctx = min(NATIVE_MAX_CONTEXT, max_context or preset["context"])
    headroom = os_headroom_gib
    if headroom is None:
        headroom = OS_HEADROOM_WIN_GIB if os.name == "nt" else OS_HEADROOM_LINUX_GIB
    extra_slots = max(0, int(slots) - 1)
    fixed_gib = preset_weights_gib(preset_name, vision=vision, context=target_ctx) + extra_slots * EXTRA_SLOT_RUNTIME_GIB
    available_for_kv = free_mib / 1024.0 - fixed_gib - headroom
    if available_for_kv <= 0:
        return None
    kv_k, kv_v = kv_override if kv_override else (preset["kv_k"], preset["kv_v"])
    dflash2 = spec_enabled and _has_dflash2(preset_name)
    bpt = kv_bytes_per_token(kv_k, kv_v, dflash2=dflash2)
    # With --kv-unified (enabled whenever slots > 1), --ctx-size is the shared total KV pool.
    raw_tokens = int((available_for_kv * (1024 ** 3)) / (bpt * 1.05))
    fitted = min(target_ctx, (raw_tokens // FIT_STEP) * FIT_STEP)
    if fitted < MIN_FIT_CONTEXT:
        if (kv_k, kv_v) != ("q4_0", "q4_0") and kv_override is None:
            bpt_q4 = kv_bytes_per_token("q4_0", "q4_0", dflash2=dflash2)
            raw_q4 = int((available_for_kv * (1024 ** 3)) / (bpt_q4 * 1.05))
            fitted_q4 = min(target_ctx, (raw_q4 // FIT_STEP) * FIT_STEP)
            if fitted_q4 >= MIN_FIT_CONTEXT:
                kv_gib = estimate_kv_gib(fitted_q4, "q4_0", "q4_0", dflash2=dflash2)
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
    kv_gib = estimate_kv_gib(fitted, kv_k, kv_v, dflash2=dflash2)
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
            (
                "nvfp4-dflash2-32g", "q8xl-dflash2-32g", "q4xl-dflash2-32g", "q4xl-dspark-32g",
                "cyber-iq4nl-32g", "unbound-q4km-32g", "uncensored-q4k-32g", "unbound-q6k-32g", "iq3-dflash2",
            )
            if blackwell
            else (
                "q4xl-dflash2-32g", "q8xl-dflash2-32g", "iq4nl-dflash2-24g", "q4xl-dspark-32g",
                "cyber-iq4nl-32g", "unbound-q4km-32g", "uncensored-q4k-32g", "unbound-q6k-32g", "iq3-dflash2",
            )
        ),
        "24gb": (
            "iq4xs-dflash2-24g", "iq4nl-dflash2-24g", "q4xl-dflash2-32g", "q4xl-dspark-32g",
            "cyber-iq4nl-32g", "uncensored-q4k-32g", "unbound-q4km-32g", "iq3-dflash2",
        ),
        "16gb": (
            "iq3-dflash2", "iq3-dflash2-q8", "iq3-dspark", "q3xl-ngram",
            "cyber-iq3-16g", "uncensored-iq3-16g", "unbound-iq3m-16g",
            "q2xl-dflash2-12g", "iq2-128k-dflash2",
        ),
        "12gb": (
            "q2xl-dflash2-12g", "iq2-128k-dflash2", "cyber-q2xl-12g", "uncensored-iq2-12g",
        ),
    }
    primary_list = tier_primary.get(tier, tier_primary["16gb"])
    engine_bytes = 660_000_000 if backend == "cuda" else 40_000_000

    items: list[dict] = []
    gpu_total_gib = round(mem_total / 1024.0, 1) if mem_total > 0 else 16.0
    for preset_id, preset in PRESETS.items():
        req_keys = [preset["target"]]
        if spec_enabled and preset.get("drafter"):
            req_keys.append(preset["drafter"])
        if vision:
            req_keys.append("mmproj_f16")

        total_model_bytes = sum(ARTIFACTS[k]["bytes"] for k in req_keys)
        missing_bytes = 0
        reused_bytes = 0
        installed = False
        file_rows: list[dict] = []
        if models_dir is not None:
            all_ok = True
            for k in req_keys:
                art = ARTIFACTS[k]
                p = models_dir / art["local"]
                present = p.is_file() and p.stat().st_size == art["bytes"]
                if present:
                    reused_bytes += art["bytes"]
                else:
                    all_ok = False
                    missing_bytes += art["bytes"]
                file_rows.append({
                    "name": art["local"],
                    "role": art["role"],
                    "repo": art["repo"],
                    "gb": round(art["bytes"] / 1e9, 2),
                    "present": present,
                })
            installed = all_ok
        else:
            missing_bytes = total_model_bytes
            for k in req_keys:
                art = ARTIFACTS[k]
                file_rows.append({
                    "name": art["local"],
                    "role": art["role"],
                    "repo": art["repo"],
                    "gb": round(art["bytes"] / 1e9, 2),
                    "present": False,
                })

        ref_total_mib = mem_total * 0.94 if mem_total > 0 else 15200.0
        fit_gpu = fit_context(ref_total_mib, preset_id, vision=vision)
        fit_now = fit_context(float(mem_free), preset_id, vision=vision) if mem_free is not None else fit_gpu
        fits_gpu = fit_gpu is not None
        fits_now = fit_now is not None
        if preset_id == default_id:
            group = "recommended"
        elif fits_gpu and preset_id in primary_list:
            group = "tailored"
        elif fits_gpu:
            group = "compact"
        else:
            group = "too_large"

        vram_weights = round(fit_gpu["fixed_gib"] if fit_gpu else preset_weights_gib(preset_id, vision=vision), 1)
        vram_kv = round(fit_gpu["kv_gib"], 1) if fit_gpu else round(
            estimate_kv_gib(preset["context"], preset["kv_k"], preset["kv_v"], dflash2=_has_dflash2(preset_id)), 1
        )
        vram_total = round(vram_weights + vram_kv, 1)
        headroom = round(max(0.0, gpu_total_gib - vram_total), 1)
        denom = max(1.0, gpu_total_gib)
        spec_effective = preset["spec_type"] if spec_enabled else "none"
        drafter_why = {
            "draft-dflash2": (
                "Pure 5-layer DFlash2 block-diffusion drafter proposing fixed 7-token blocks with FP16 draft KV "
                "(maximizes CUDA graph replay hit rate and avoids ngram-mod thrashing on RTX 5090)."
            ),
            "ngram-mod,draft-dflash2": (
                "Stacks zero-VRAM prompt n-gram matching (big wins on code edits and refactors) with a "
                "5-layer DFlash2 block-diffusion drafter proposing up to 7 tokens per verification pass."
            ),
            "ngram-mod,draft-dspark": (
                "Stacks zero-VRAM prompt n-gram matching with DSpark's lightweight Markov prediction head "
                "(up to 5 draft tokens per pass) for minimal draft-step latency."
            ),
            "ngram-mod": (
                "Runs zero-VRAM prompt n-gram speculative decoding (up to 16 tokens) — accelerates file edits "
                "while dedicating 100% of VRAM to higher-precision weights and context."
            ),
        }.get(spec_effective, "Speculative decoding is disabled (--no-spec); every token runs a standard target pass.")
        short_label = preset.get("short") or preset["title"].split(" · ")[0]
        tone = preset.get("tone") or (
            "warn" if preset.get("category") == "cybersecurity"
            else "sub" if preset.get("category") == "uncensored"
            else ("accent" if preset_id == default_id else "good")
        )
        items.append({
            "id": preset_id,
            "category": preset.get("category", "standard"),
            "short": short_label,
            "tone": tone,
            "title": preset["title"],
            "bytes": total_model_bytes,
            "missing_bytes": missing_bytes,
            "quant_badge": preset["quant_badge"],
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
            "vram_gib": vram_weights,
            "kv_gib": vram_kv,
            "total_vram_gib": vram_total,
            "gpu_total_gib": gpu_total_gib,
            "headroom_gib": headroom,
            "vram_weights_pct": round(min(100.0, vram_weights / denom * 100.0), 1),
            "vram_kv_pct": round(min(100.0, vram_kv / denom * 100.0), 1),
            "download_gb": round((total_model_bytes + engine_bytes) / 1e9, 1),
            "model_gb": round(total_model_bytes / 1e9, 1),
            "missing_gb": round(missing_bytes / 1e9, 1),
            "reused_gb": round(reused_bytes / 1e9, 1),
            "files": file_rows,
            "installed": installed,
            "drafter_label": preset["drafter_label"] if spec_enabled else "speculative decoding off",
            "drafter_why": drafter_why,
            "spec_type": spec_effective,
            "target_repo": ARTIFACTS[preset["target"]]["repo"],
            "quality_score": preset["quality_score"],
            "quality_label": preset["quality_label"],
            "speed_score": preset["speed_score"],
            "speed_label": preset["speed_label"],
            "tagline": preset["tagline"],
            "why_choose": preset["why_choose"],
            "best_for": preset["best_for"],
            "tradeoff": preset["tradeoff"],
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
    api_host: str = LOCAL_HOST  # "127.0.0.1", "0.0.0.0", or one local IPv4 address
    api_key: str = ""
    api_port: int = 8001
    station_port: int = 8011
    lan: bool = False  # legacy shorthand for api_host="0.0.0.0"
    autostart: bool = True
    close_action: str = "stop"  # "stop" | "keep"
    gpu_match: str = ""  # empty: auto-pick strongest discrete GPU (e.g. RTX 5090 or RX 6800 XT)
    context_size: int = 0  # 0 = preset default; else explicit target up to 1,048,576 (1M native)
    kv_cache: str = "auto"  # "auto" | "q8_0/q4_0" | "q4_0/q4_0" | "q8_0/q8_0" | "f16/f16"
    slots: int = 1  # 1..4 concurrent requests sharing the unified KV pool
    main_first: bool = False  # Expose inkling-2-mini-subagent with subagent context budget when slots >= 2
    reasoning_effort: str = "medium"
    draft_tokens: int = 0  # 0 = preset default (7 for DFlash2, 5 for DSpark); else 1..15
    draft_sampling: str = "probabilistic"  # "probabilistic" (faster reasoning) | "greedy"
    vision: bool = False
    spec_enabled: bool = True
    fit_context: bool = True
    register_clients: bool = True
    agents: list[str] = field(default_factory=lambda: list(DEFAULT_AGENTS))
    open_window: bool = True
    check_updates: bool = True
    ram_cache_gib: int = 8  # Host-RAM prefix cache in GiB (0 = off, up to 128)
    cache_ram_mib: int = 8192  # Legacy MiB setting; synced with ram_cache_gib
    ctx_checkpoints: int = 16
    checkpoint_min_step: int = 8192
    llama_server_bin: str = ""
    models_dir: str = ""
    extra_args: str = ""
    extra_env: str = ""
    mock: bool = False
    config_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def bind_host(self) -> str:
        if self.api_host and self.api_host != LOCAL_HOST:
            return self.api_host
        return ANY_HOST if self.lan else LOCAL_HOST

    @property
    def shared(self) -> bool:
        return self.bind_host != LOCAL_HOST

    @property
    def api_base_url(self) -> str:
        host = LOCAL_HOST if self.bind_host in (LOCAL_HOST, ANY_HOST) else self.bind_host
        return f"http://{host}:{self.api_port}/v1"

    @property
    def effective_cache_ram_mib(self) -> int:
        return max(0, int(self.ram_cache_gib)) * 1024

    @property
    def key_file_path(self) -> Path:
        return data_dir() / KEY_FILE

    def effective_kv(self, preset_name: str | None = None) -> tuple[str, str]:
        return parse_kv_cache(self.kv_cache, preset_name or self.preset)

    def effective_target_context(self, preset_name: str | None = None) -> int:
        if self.context_size and self.context_size >= MIN_FIT_CONTEXT:
            return min(NATIVE_MAX_CONTEXT, int(self.context_size))
        return PRESETS[preset_name or self.preset]["context"]

    def effective_draft_tokens(self, preset_name: str | None = None) -> int:
        if self.draft_tokens and self.draft_tokens > 0:
            return min(MAX_DRAFT_TOKENS, int(self.draft_tokens))
        return int(PRESETS[preset_name or self.preset].get("draft_n_max") or 7)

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
        if self.kv_cache not in KV_CACHE_CHOICES:
            raise ValueError(f"kv_cache must be one of {KV_CACHE_CHOICES}")
        if self.draft_sampling not in DRAFT_SAMPLING_MODES:
            raise ValueError(f"draft_sampling must be one of {DRAFT_SAMPLING_MODES}")
        if self.context_size != 0 and not (MIN_FIT_CONTEXT <= self.context_size <= NATIVE_MAX_CONTEXT):
            raise ValueError(f"context_size must be 0 or between {MIN_FIT_CONTEXT} and {NATIVE_MAX_CONTEXT}")
        if not 1 <= self.slots <= MAX_SLOTS:
            raise ValueError(f"slots must be between 1 and {MAX_SLOTS}")
        if not 0 <= self.draft_tokens <= MAX_DRAFT_TOKENS:
            raise ValueError(f"draft_tokens must be between 0 and {MAX_DRAFT_TOKENS}")
        if not 0 <= self.ram_cache_gib <= MAX_RAM_CACHE_GIB:
            raise ValueError(f"ram_cache_gib must be between 0 and {MAX_RAM_CACHE_GIB}")
        try:
            ipaddress.IPv4Address(self.api_host or LOCAL_HOST)
        except ValueError as exc:
            raise ValueError(f"Invalid api_host: {self.api_host}") from exc
        if self.api_key and not API_KEY_PATTERN.fullmatch(self.api_key):
            raise ValueError("Invalid api_key format")
        if any(a not in AGENT_IDS for a in self.agents):
            raise ValueError(f"agents must be a subset of {AGENT_IDS}")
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
    "api_host": str,
    "api_key": str,
    "api_port": int,
    "station_port": int,
    "lan": bool,
    "autostart": bool,
    "close_action": str,
    "gpu_match": str,
    "context_size": int,
    "kv_cache": str,
    "slots": int,
    "main_first": bool,
    "reasoning_effort": str,
    "draft_tokens": int,
    "draft_sampling": str,
    "vision": bool,
    "spec_enabled": bool,
    "fit_context": bool,
    "register_clients": bool,
    "agents": list,
    "open_window": bool,
    "check_updates": bool,
    "ram_cache_gib": int,
    "cache_ram_mib": int,
    "ctx_checkpoints": int,
    "checkpoint_min_step": int,
    "llama_server_bin": str,
    "models_dir": str,
    "extra_args": str,
    "extra_env": str,
}


def settings_path() -> Path:
    return data_dir() / CONFIG_NAME


def save_settings(values: dict, path: Path | None = None) -> Path:
    path = path or settings_path()
    current: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            current = loaded
    current.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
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
    if "ram_cache_gib" not in file_values and "cache_ram_mib" in file_values:
        config.ram_cache_gib = max(0, min(MAX_RAM_CACHE_GIB, int(file_values["cache_ram_mib"]) // 1024))
    if file_values.get("register_clients") is False and "agents" not in file_values:
        config.agents, config.register_clients = [], True
    if "api_host" not in file_values and file_values.get("lan"):
        config.api_host = ANY_HOST
    if "preset" in file_values:
        config.preset_explicit = True
    for key, value in (overrides or {}).items():
        if value is not None:
            setattr(config, key, value)
            if key == "preset":
                config.preset_explicit = True
            elif key == "lan" and value and not (overrides or {}).get("api_host"):
                config.api_host = ANY_HOST
            elif key == "ram_cache_gib":
                config.cache_ram_mib = int(value) * 1024
    config.cache_ram_mib = config.effective_cache_ram_mib
    config.validate()
    return config
