# Inkling Station

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/mfgakilae)

One executable file that installs, configures, and runs **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B Looped MoE, 3.4B physical / 5.4B effective active parameters) locally on **`llama.cpp` (`b12910`, CUDA 13.5 + custom NVFP4 KV cache)** with stacked speculative decoding (**`ngram-mod` + DFlash2 / DSpark**) — **no Python, no WSL2, no Docker, and no admin/root rights required** on either Windows or Linux.

Built with the same live dashboard and single-file executable workflow as [`mfgAkilae/QwenStation`](https://github.com/mfgAkilae/QwenStation), with **automatic startup GPU detection** and a **pre-download GPU-tailored model picker** across:

- **NVIDIA RTX 5090 (32 GB · Blackwell SM120 · CUDA 13.5)** — defaults to official **`ggml-org` NVFP4** (original checkpoint NVFP4 experts + Q8_0 attention, KLD 0.0029 vs BF16) + `DFlash2 Q8` up to **262K** context, with near-lossless `UD-Q8_K_XL + DFlash2 BF16`, `UD-Q4_K_XL`, `DSpark A/B`, and low-VRAM co-run alternatives selectable before downloading.
- **24 GB GPUs (RTX 4090 / RTX 3090 / AMD RX 7900 XTX)** — defaults to `UD-IQ4_XS + DFlash2 Q8` (262K), alongside official `ggml-org` imatrix `IQ4_NL` and `UD-Q4_K_XL`.
- **AMD Radeon RX 6800 XT & 16 GB GPUs (Vulkan or Linux ROCm/HIP `gfx1030`)** — defaults to `UD-IQ3_XXS + DFlash2 Q4` (64K), alongside `DFlash2 Q8`, `DSpark`, `UD-Q3_K_XL + ngram-mod` (highest 3-bit quality), and `UD-Q2_K_XL` / `UD-IQ2_XXS` (128K + Vision).
- **12 GB GPUs (e.g. RTX 3080 Ti / RTX 4070 / RX 6700 XT)** — defaults to `UD-Q2_K_XL + DFlash2 Q4` (~64K), alongside ultra-compact `UD-IQ2_XXS + DFlash2 Q8`.

---

## Install on Windows

1. Download **`Inkling-Station-Setup-0.11.0.exe`** from the [Releases page](https://github.com/mfgAkilae/InklingStation/releases/latest) and run it.
   - SmartScreen warns because the executable is unsigned: click **More info**, then **Run anyway**.
2. On startup, Inkling Station discovers every GPU in your machine, automatically selects the relevant discrete GPU, and opens the setup window **before downloading anything**.
3. Pick from the **GPU-tailored models** presented directly in the Model Studio — filterable by **Standard**, **Cybersecurity**, and **Uncensored** (keeping the recommended default or switching to Max Quality, Balanced 4-Bit, Cyber IQ4_NL/IQ3, Unbound v3.1 Anti-Overthink, AtomicChat Uncensored, DSpark A/B, or Compact / 128K), choose your model folder (defaults to `<largest-local-drive>:\InklingStation\models`), and click **Download & set up**:
   - Downloads pinned `llama.cpp b12910` (custom CUDA 13.5.37 + NVFP4 KV cache bundle for Windows NVIDIA, or upstream `b12910` CUDA 13.5 / Vulkan).
   - Downloads your chosen mainline GGUF target + speculative drafter with resumable byte-exact verification.
   - Installs the app into `%LOCALAPPDATA%\Programs\Inkling Station` with Start Menu & Desktop shortcuts and an Add/Remove Programs uninstall entry (an existing installation updates automatically without a click).

To uninstall the app and shortcuts (keeping downloaded engine binaries and models intact):

```powershell
Inkling-Station.exe --uninstall
```

## Install on Linux

1. Download **`Inkling-Station-0.11.0-x86_64.AppImage`** from the [Releases page](https://github.com/mfgAkilae/InklingStation/releases/latest).
2. Make it executable and start it:

```sh
chmod +x Inkling-Station-0.11.0-x86_64.AppImage
./Inkling-Station-0.11.0-x86_64.AppImage
```

On headless servers or containers without FUSE, run once with `--appimage-extract-and-run --setup` (or pass `--preset <id>` after checking `--list-presets`).

- Self-installs into `~/.local/share/inkling-station/app` with CLI launcher `~/.local/bin/inkling-station`, application menu entry, and icon (zero system Python or root rights required).
- Automatically detects NVIDIA (`nvidia-smi` -> CUDA 13.5) and AMD (`amdgpu` sysfs -> Vulkan, or optional native ROCm/HIP `gfx1030` via `./build-llamacpp-rocm-gfx1030.sh`).
- Uninstall anytime with `inkling-station --uninstall`.

---

## Startup GPU Detection & Pre-Download Model Selection

At every launch, Inkling Station enumerates **all physical GPUs** (NVIDIA via `nvidia-smi`, AMD/Intel via 64-bit Windows Registry + WDDM or Linux `amdgpu` sysfs):

1. Filters out virtual / remote display adapters and integrated GPUs (e.g. `AMD Radeon(TM) Graphics`, `Intel UHD Graphics`).
2. Evaluates total VRAM (`>= 10 GiB` minimum) and **live free VRAM** on every discrete GPU — selecting the strongest capable discrete GPU that fits right now (and automatically choosing a free secondary discrete GPU if your primary card is currently occupied by another engine).
3. Builds a **GPU-tailored model catalog** ranked for that exact GPU architecture and VRAM tier, pre-selecting the recommended default while letting you switch to any tailored alternative **before downloading a single byte**.
4. Pins `llama-server` exclusively to the chosen GPU (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<idx>`, `--split-mode none --main-gpu 0` on CUDA; `--device <VulkanX|ROCmX>` matched via `llama-server --list-devices` on Vulkan/ROCm).
5. On multi-GPU hosts, a **GPU selector dropdown** appears directly in the GPU panel so you can stay on **Auto (relevant GPU)** or pin any card with one click (which immediately refreshes the tailored model list for the newly selected GPU).

---

## GPU-Tailored Models & Presets

### RTX 5090 / 32 GB VRAM (CUDA 13.5)

| Preset | Model + Drafter | Spec stack | KV cache | Target ctx | Use case |
|---|---|---|---:|---:|---|
| **`nvfp4-dflash2-32g`** *(RTX 5090 Default)* | Official `ggml-org` `NVFP4` (17.6 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **262K** | Native Blackwell NVFP4 experts + Q8_0 rest (KLD 0.0029 vs BF16) |
| `q8xl-dflash2-32g` | `UD-Q8_K_XL` (22.9 GB) + `DFlash2 BF16` (1.00 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **262K** | Near-lossless 8-bit weights + unquantized BF16 reference drafter |
| `q4xl-dflash2-32g` | `UD-Q4_K_XL` (17.6 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **262K** | Universal 4-bit dynamic quant (default on non-Blackwell 32 GB GPUs) |
| `q4xl-dspark-32g` | `UD-Q4_K_XL` (17.6 GB) + `DSpark Q8` (0.50 GB) | `ngram-mod,draft-dspark` | `q8_0/q4_0` | **262K** | Mainline DSpark Markov drafter for A/B speed comparison |

### 24 GB GPUs (RTX 4090 / RTX 3090 / RX 7900 XTX)

| Preset | Model + Drafter | Spec stack | KV cache | Target ctx | Use case |
|---|---|---|---:|---:|---|
| **`iq4xs-dflash2-24g`** *(24 GB Default)* | `UD-IQ4_XS` (15.7 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **262K** | Compact 4-bit dynamic quant fitting full 262K in 24 GB |
| `iq4nl-dflash2-24g` | Official `ggml-org` `IQ4_NL` (17.6 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **192K** | Official imatrix 4-bit experts + Q8_0 attention/coda |

### AMD RX 6800 XT & 16 GB GPUs (Vulkan / ROCm / CUDA)

| Preset | Model + Drafter | Spec stack | KV cache | Target ctx | Use case |
|---|---|---|---:|---:|---|
| **`iq3-dflash2`** *(16 GB Default)* | `UD-IQ3_XXS` (11.7 GB) + `DFlash2 Q4` (0.30 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **64K** | Best all-rounder for 16 GB GPUs (also fast low-VRAM co-run option) |
| `iq3-dflash2-q8` | `UD-IQ3_XXS` (11.7 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **48K** | Higher draft acceptance with Q8_0 drafter inside 16 GB |
| `iq3-dspark` | `UD-IQ3_XXS` (11.7 GB) + `DSpark Q8` (0.50 GB) | `ngram-mod,draft-dspark` | `q8_0/q4_0` | **48K** | A/B comparison with mainline DSpark |
| `q3xl-ngram` | `UD-Q3_K_XL` (13.6 GB) + *no drafter* | `ngram-mod` (0 MB VRAM) | `q8_0/q4_0` | **32K** | Highest 3-bit precision in 16 GB |

### 12 GB GPUs (RTX 3080 Ti / RTX 4070 / RX 6700 XT) & 16 GB Long-Context

| Preset | Model + Drafter | Spec stack | KV cache | Target ctx | Use case |
|---|---|---|---:|---:|---|
| **`q2xl-dflash2-12g`** *(12 GB Default)* | `UD-Q2_K_XL` (9.1 GB) + `DFlash2 Q4` (0.30 GB) | `ngram-mod,draft-dflash2` | `q8_0/q4_0` | **64–128K** | Best 2-bit XL quality for 12 GB GPUs, or 128K + Vision on 16 GB |
| `iq2-128k-dflash2` | `UD-IQ2_XXS` (8.5 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` | `q8_0/q8_0` | **96–128K** | Smallest 8.5 GB footprint for maximum context headroom |

### Specialized Models — One-Click Download & Load (Apache-2.0, DFlash2 Compatible)

Just like Qwen Station, the live dashboard includes a dedicated **Specialized models** card grid (with a **Standard** quick-switch pill bar and live inline download progress) plus a dynamic **Model / Weights** selector under **Settings**. Every variant serves on the same API endpoint and model ID (`inkling-2-mini`), and every community checkpoint is GGUF v3 header-verified (`general.architecture=inkling2_loop`, `context_length=1,048,576`, `vocab=200,058`) for stock `llama.cpp b12905` + `DFlash2`:

| Category | Preset | Model + Drafter | GPU Tier | Target ctx | Highlights |
|---|---|---|---|---:|---|
| **Cybersecurity · Red-Team** | `cyber-iq4nl-32g` | `sergiogmn` `Cyber IQ4_NL` (17.6 GB) + `DFlash2 Q8` | 24–32 GB | **262K** | Surgical 0.0065% edit (20/704 tensors) for authorized security research & red-team engineering |
| **Cybersecurity · 16 GB** | `cyber-iq3-16g` | `Saiko016` `Cyber UD-IQ3_XXS` (11.6 GB) + `DFlash2 Q4` | 16 GB | **64K** | 16 GB Cybersecurity build (RX 6800 XT / RTX 4080/5080) with DFlash2 acceleration |
| **Cybersecurity · 12 GB** | `cyber-q2xl-12g` | `Saiko016` `Cyber UD-Q2_K_XL` (9.1 GB) + `DFlash2 Q4` | 12–16 GB | **64–128K** | Compact Cybersecurity build for 12 GB GPUs or 128K log triage on 16 GB |
| **Uncensored · Fast Think** | `unbound-q4km-32g` | `nokeepai` `Unbound v3.1 Q4_K_M` (17.8 GB) + `DFlash2 Q8` | 24–32 GB | **262K** | Conversation-aware abliteration + Prime anti-overthinking add-on for faster reasoning |
| **Uncensored · High Precision** | `unbound-q6k-32g` | `nokeepai` `Unbound v3.1 Q6_K` (23.6 GB) + `DFlash2 Q8` | 32 GB | **262K** | Near-lossless 6-bit uncensored + Prime anti-overthink for RTX 5090 / 32 GB GPUs |
| **Uncensored · Fast Think** | `unbound-iq3m-16g` | `nokeepai` `Unbound v3.1 IQ3_M` (13.3 GB) + `ngram-mod` | 16 GB | **48K** | Higher 3-bit Unbound v3.1 quality + Prime anti-overthink in 16 GB |
| **Uncensored · Compact 4-Bit** | `uncensored-q4k-32g` | `AtomicChat` `Uncensored AD-Q4_K` (16.5 GB) + `DFlash2 Q8` | 24–32 GB | **262K** | Compact 16.5 GB Adaptive-Dynamic 4-bit uncensored build (1.76M+ downloads) |
| **Uncensored · 16 GB** | `uncensored-iq3-16g` | `AtomicChat` `Uncensored AD-IQ3_XXS` (12.7 GB) + `DFlash2 Q4` | 16 GB | **48K** | 16 GB Adaptive-Dynamic uncensored build with DFlash2 Q4 |
| **Uncensored · 12 GB** | `uncensored-iq2-12g` | `AtomicChat` `Uncensored AD-IQ2_M` (8.7 GB) + `DFlash2 Q4` | 12–16 GB | **64–128K** | Compact 8.7 GB uncensored build for 12 GB GPUs or 128K on 16 GB |

---

## Settings, 1M Context, Native NVFP4 / FP8 KV Cache & Subagents

Click **Settings** in the dashboard header to configure every runtime option without editing config files:

- **Context Size (up to 1,048,576 · 1M native) & Native NVFP4 / FP8 KV Cache:** Inkling 2 Mini and DFlash2 natively support up to **1M tokens** (NoPE global attention + SWA-1024). Choose preset default, 32K–1M, or a custom token count with live KV VRAM estimates, and pick between **`nvfp4/nvfp4`** (custom CUDA 13.5.37 patch in [`patches/llamacpp-b12910-nvfp4-kv.patch`](patches/llamacpp-b12910-nvfp4-kv.patch) using native Blackwell FP4 E2M1 + UE4M3 microscaled 16-element sub-blocks and MSE-optimal scales — **200+ tok/s at 512K** on RTX 5090 with **96.2% FP16 top-1 agreement**), **`f8_e4m3/nvfp4`** (FP8 K + NVFP4 V — lower KLD and less VRAM than `q8_0/q4_0`), **`q8_0/nvfp4`**, true FP8 (`f8_e4m3/f8_e4m3`), `q8_0/q4_0`, `q4_0/q4_0`, and `iq4_nl/iq4_nl`. On builds without the NVFP4 KV patch (e.g. Vulkan or stock Linux `b12910`), Inkling Station automatically falls back `nvfp4` to `q4_0` with a clear warning.

### Measured RTX 5090 KV Cache Comparison (`llama.cpp b12910`, CUDA 13.5.37, `Inkling-2-Mini-NVFP4` + `DFlash2 Q8`)

| KV Cache | Context | VRAM Delta | 4K Plain Decode | 4K Tools Decode | Prefill | Mean KLD vs FP16 | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nvfp4/nvfp4`** *(MSE UE4M3)* | 262K | **22.1 GiB** | **232.7 tok/s** | **203.6 tok/s** | 4,562 tok/s | 0.0167 | **96.21%** |
| **`nvfp4/nvfp4`** *(MSE UE4M3)* | **524K** | **26.1 GiB** | **234.7 tok/s** | **200.2 tok/s** | 4,642 tok/s | 0.0167 | **96.21%** |
| **`f8_e4m3/nvfp4`** *(MSE UE4M3)* | 262K | **23.0 GiB** | 223.1 tok/s | 188.6 tok/s | **4,656 tok/s** | **0.0127** | 96.08% |
| `f8_e4m3/f8_e4m3` | 262K | 23.9 GiB | 232.9 tok/s | 202.4 tok/s | 4,697 tok/s | 0.0111 | 96.47% |
| `q8_0/q4_0` | 262K | 23.1 GiB | 198.6 tok/s | 198.1 tok/s | 4,408 tok/s | 0.0130 | 95.56% |
| `q4_0/q4_0` | 262K | 22.1 GiB | 251.9 tok/s | 193.8 tok/s | 4,485 tok/s | 0.0158 | 95.82% |
- **Parallel Slots & Subagents (`Main session first`):** Run 1–4 concurrent requests sharing a unified KV cache pool (`--kv-unified`). With 2+ slots and **Subagents** enabled, Inkling Station exposes `inkling-2-mini-subagent` from the same loaded weights (zero extra VRAM) and registers it across your selected coding agents with a bounded subagent context window.
- **Faster Reasoning & Speculative Decoding:** Defaults to **probabilistic** speculative draft sampling (`--spec-draft-sampling probabilistic` — lossless rejection sampling at target temperature for faster high-entropy reasoning), quantized draft KV (`--spec-draft-type-k/v`), minimal sampler chain (`--samplers top_k;top_p;temperature`), configurable draft tokens, default reasoning effort (`none`..`max`), host-RAM prefix cache (`0–128 GiB`), and Vision toggle.
- **API & Coding Agents:** Bind to `127.0.0.1`, `0.0.0.0`, or a specific local IPv4 address; generate Bearer API keys (`--api-key-file`); and toggle automatic registration for **T3 Code**, **OpenCode**, **Pi**, **DeepSeek Harness**, and **Copilot (VS Code)**.

---

## T3 Code, OpenCode & Pi Integration

Once the server reaches `ready` (or immediately when toggled in **Settings -> Coding agents**), Inkling Station idempotently registers **`inkling/inkling-2-mini`** (and **`inkling/inkling-2-mini-subagent`** when subagents are enabled) with timestamped backups across your selected coding agents:

- **OpenCode:** `~/.config/opencode/opencode.json`
- **Pi / T3 Code:** `~/.pi/agent/models.json` (Base URL `http://127.0.0.1:8001/v1`)
- **DeepSeek Harness:** `~/.dsh/profiles/desktop/cordis.patch.yml` (+ `.env`)
- **VS Code Copilot:** `chatLanguageModels.json` (Custom Endpoint group `Inkling Station`)

---

## Built-In Safeguards

1. **Automatic VRAM Context Fitting (`fit_context`)**: Measures real free VRAM before launch (including DFlash2's 5-layer KV cache and CUDA/Vulkan compute buffers) and shrinks the context window in 8K steps — or falls back to `q4_0/q4_0` KV — before OS GPU paging can degrade throughput.
2. **Mainline GGUF Layout Enforcement**: Pulls official `ggml-org` GGUFs or `Mainline_Support/*.gguf_file` from `unsloth/Inkling-2-Mini-GGUF` (including the mainline DSpark file), avoiding Unsloth Studio layout mismatches and `markov_w1.weight has wrong shape` errors.
3. **SWA-1024 Prefix Cache Checkpoints**: Launches with `--cache-ram 8192 --ctx-checkpoints 16 --checkpoint-min-step 8192` so warm multi-turn agent tool calls reuse the prefix cache across sliding-window boundaries without excessive cold-prefill sync stalls.
4. **GPU-Side Speculative Sampling & CUDA Optimizations**: Launches with `--backend-sampling --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 --repeat-penalty 1.0 --jinja --reasoning on` (avoiding 200,058-vocab CPU logit sorting every speculative verification round) plus `GGML_CUDA_PDL=1` and `GGML_CUDA_GRAPH_OPT=1` on CUDA, and disables conflicting implicit Vulkan overlays (`VK_LOADER_LAYERS_DISABLE=~implicit~`) on Windows Vulkan.
5. **Live Streaming Telemetry & Zero-GPU Dashboard Window**: Combines `GET /slots` with `slot print_timing` logs and `/metrics` for real-time decode/prefill `tok/s` without completion spikes, and launches the standalone Chromium/Edge dashboard window with `--disable-gpu --disable-gpu-compositing --disable-extensions` so the UI never consumes VRAM or an extra WDDM/NVRM GPU context on the inference GPU.
6. **Vision Off by Default for Coding**: Saves ~640 MiB VRAM (`mmproj-F16.gguf`) for context and drafters; opt in anytime with `--vision`.

---

## CLI, Benchmarking & Building from Source

CLI examples (works identically with `Inkling-Station.exe`, `inkling-station`, or `python run-station.py`):

```powershell
Inkling-Station.exe --list-presets                    # Show GPU-tailored models & fit for your detected GPU
Inkling-Station.exe --check                           # JSON report of GPUs, tailored catalog, backend & VRAM fit
Inkling-Station.exe --dry-run                         # Print resulting llama-server CLI & GPU pinning
Inkling-Station.exe --gpu 6800 --backend vulkan       # Pin a specific GPU and backend
Inkling-Station.exe --mock --preset nvfp4-dflash2-32g # Preview live dashboard UI without a GPU
Inkling-Station.exe --uninstall                       # Remove installed app & shortcuts (keeps models)
```

Benchmarking a running station (`http://127.0.0.1:8001`):

```powershell
python bench-inkling.py --label rtx5090-nvfp4-dflash2 --ctx-probe 32768
python bench-inkling.py --label rx6800xt-iq3-dflash2 --ctx-probe 16384
```

Building the release executables from source:

- **Windows:** `.\build-exe.ps1 -Release` — runs unit tests, builds `dist\Inkling-Station-Setup-<version>.exe` + `.sha256` with PyInstaller.
- **Linux (or WSL2):** `python3 build-linux.py` — runs unit tests, downloads & SHA256-verifies standalone Python 3.12 + static AppImage runtime, builds `dist/Inkling-Station-<version>-x86_64.AppImage` + `.sha256`.
- **Optional Linux ROCm/HIP (`gfx1030`):** `./build-llamacpp-rocm-gfx1030.sh`, then launch with `--backend rocm --llama-bin ./bin/rocm-gfx1030/llama-server`.

## License

Inkling Station is licensed under the [MIT License](LICENSE).

This repository does not ship `llama.cpp` binaries or model weights; setup downloads them directly from GitHub and Hugging Face (see [MODELS.md](MODELS.md)). `llama.cpp` is MIT-licensed; [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) are Apache-2.0-licensed.
