# Inkling Station

One executable file that installs, configures, and runs **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B Looped MoE, 3.4B physical / 5.4B effective active parameters) locally on **`llama.cpp` (`b12905`)** with stacked speculative decoding (**`ngram-mod` + DFlash2 / DSpark**) — **no Python, no WSL2, no Docker, and no admin/root rights required** on either Windows or Linux.

Built with the same live dashboard and single-file executable workflow as [`mfgAkilae/QwenStation`](https://github.com/mfgAkilae/QwenStation), with **automatic startup GPU detection** across:

- **NVIDIA RTX 5090 (32 GB · CUDA 13.5 / Blackwell SM120)** — auto-selects `cuda`, downloads `llama.cpp b12905` + bundled `cudart`, and defaults to `q4xl-dflash2-32g` (up to **262K** context) or near-lossless `q8xl-dflash2-32g`.
- **AMD Radeon RX 6800 XT (16 GB · Vulkan or Linux ROCm/HIP `gfx1030`)** — auto-selects `vulkan`, downloads `llama.cpp b12905`, and defaults to `iq3-dflash2` (up to **64K** context in 16 GB VRAM).
- **12 GB GPUs (e.g. RTX 3080 Ti)** — supported via `iq2-128k-dflash2` with automatic VRAM context fitting.

---

## Install on Windows

1. Download **`Inkling-Station-Setup-0.3.0.exe`** from the [Releases page](https://github.com/mfgAkilae/InklingStation/releases/latest) and run it.
   - SmartScreen warns because the executable is unsigned: click **More info**, then **Run anyway**.
2. On startup, Inkling Station inspects every GPU in your machine, automatically selects the relevant discrete GPU (skipping integrated/virtual GPUs and busy primary cards if another capable GPU is free), picks the matching backend (`CUDA 13.5` or `Vulkan`) and preset, and opens the guided setup window.
3. Choose the folder for the model files (defaults to `<largest-local-drive>:\InklingStation\models`) and click **Set up**:
   - Downloads pinned `llama.cpp b12905` (CUDA 13.5 + `cudart` for NVIDIA, or Vulkan for AMD).
   - Downloads the verified `Mainline_Support` GGUF target + speculative drafter with resumable byte-exact verification.
   - Installs the app into `%LOCALAPPDATA%\Programs\Inkling Station` with Start Menu & Desktop shortcuts and an Add/Remove Programs uninstall entry (an existing installation updates automatically without a click).

To uninstall the app and shortcuts (keeping downloaded engine binaries and models intact):

```powershell
Inkling-Station.exe --uninstall
```

## Install on Linux

1. Download **`Inkling-Station-0.3.0-x86_64.AppImage`** from the [Releases page](https://github.com/mfgAkilae/InklingStation/releases/latest).
2. Make it executable and start it:

```sh
chmod +x Inkling-Station-0.3.0-x86_64.AppImage
./Inkling-Station-0.3.0-x86_64.AppImage
```

On headless servers or containers without FUSE, run once with `--appimage-extract-and-run --setup`.

- Self-installs into `~/.local/share/inkling-station/app` with CLI launcher `~/.local/bin/inkling-station`, application menu entry, and icon (zero system Python or root rights required).
- Automatically detects NVIDIA (`nvidia-smi` -> CUDA 13.5) and AMD (`amdgpu` sysfs -> Vulkan, or optional native ROCm/HIP `gfx1030` via `./build-llamacpp-rocm-gfx1030.sh`).
- Uninstall anytime with `inkling-station --uninstall`.

---

## Startup GPU Detection & Multi-GPU Pinning

At every launch, Inkling Station enumerates **all physical GPUs** (NVIDIA via `nvidia-smi`, AMD/Intel via 64-bit Windows Registry + WDDM or Linux `amdgpu` sysfs) and selects the relevant GPU automatically:

1. Filters out virtual / remote display adapters and integrated GPUs (e.g. `AMD Radeon(TM) Graphics`, `Intel UHD Graphics`).
2. Checks total VRAM (`>= 10 GiB` minimum for full GPU offload) and **live free VRAM** on every discrete GPU.
3. Selects the strongest capable discrete GPU that fits Inkling 2 Mini right now — and if your primary GPU is currently occupied by another engine (e.g. Qwen Station), automatically selects a free secondary discrete GPU (such as an RX 6800 XT or RTX 3080 Ti) and logs the reason.
4. Pins `llama-server` exclusively to the chosen GPU (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<idx>`, `--split-mode none --main-gpu 0` on CUDA; `--device <VulkanX|ROCmX>` matched via `llama-server --list-devices` on Vulkan/ROCm).
5. On multi-GPU hosts, a **GPU selector dropdown** appears directly in the GPU panel so you can stay on **Auto (relevant GPU)** or pin any specific card with one click (or via `--gpu 5090` / `--gpu 6800`).

---

## Why Inkling 2 Mini?

| Property | Practical impact for local coding |
|---|---|
| **26.4B Looped MoE · 3.4B physical / 5.4B effective (3x loop)** | Reads a fraction of the weights per token compared to a dense 27B model, delivering high decode throughput on both 1.79 TB/s (RTX 5090) and 512 GB/s (RX 6800 XT) memory buses. |
| **20x SWA-1024 + 4x Global Attention (GQA 8 heads)** | Only 8 of the 48 logical layers hold full long-range KV cache (~17.6 KB/token at `q8_0/q8_0`, ~13.6 KB/token at `q8_0/q4_0`), fitting **262K** on 32 GB and **64K–128K** on 16 GB. |
| **Stacked Speculative Decoding (`ngram-mod` + DFlash2 / DSpark)** | Combines zero-VRAM prompt n-gram matching (huge speedup on code edits and refactors) with a tiny 300 MB–1.0 GB block-diffusion (`draft-dflash2`) or Markov (`draft-dspark`) drafter in mainline `b12905`. |
| **Native reasoning levels & tool calling** | The built-in Jinja template supports all 7 `reasoning_effort` levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) and integrates out of the box with **T3 Code**, **OpenCode**, and **Pi**. |

---

## Presets

### RTX 5090 / 24–32 GB VRAM (CUDA 13.5)

| Preset | Target + Drafter | Spec stack | KV cache | Target context | Use case |
|---|---|---|---:|---:|---|
| **`q4xl-dflash2-32g`** *(32 GB Default)* | `UD-Q4_K_XL` (17.6 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q8_0` | **262K** | RTX 5090 speed sweet spot with generous VRAM headroom |
| `q8xl-dflash2-32g` | `UD-Q8_K_XL` (22.9 GB) + `DFlash2 BF16` (1.00 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q8_0` | **262K** | Near-lossless 8-bit weights + BF16 reference drafter |
| `q4xl-dspark-32g` | `UD-Q4_K_XL` (17.6 GB) + `DSpark Q8` (0.50 GB) | `ngram-mod,draft-dspark` (`n_max=5`) | `q8_0/q8_0` | **262K** | A/B comparison against DFlash2 |

### RX 6800 XT / 12–16 GB VRAM (Vulkan / ROCm)

| Preset | Target + Drafter | Spec stack | KV cache | Target context | Use case |
|---|---|---|---:|---:|---|
| **`iq3-dflash2`** *(16 GB Default)* | `UD-IQ3_XXS` (11.7 GB) + `DFlash2 Q4` (0.30 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q4_0` | **64K** | Best all-rounder for 16 GB cards |
| `iq3-dflash2-q8` | `UD-IQ3_XXS` (11.7 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q4_0` | **48K** | Near-lossless Q8 drafter in 16 GB |
| `iq3-dspark` | `UD-IQ3_XXS` (11.7 GB) + `DSpark Q8` (0.50 GB) | `ngram-mod,draft-dspark` (`n_max=5`) | `q8_0/q4_0` | **48K** | A/B comparison with mainline DSpark |
| `q3xl-ngram` | `UD-Q3_K_XL` (13.6 GB) + *no drafter* | `ngram-mod` (0 MB VRAM) | `q8_0/q4_0` | **32K** | Highest 3-bit quality in 16 GB |
| `iq2-128k-dflash2` | `UD-IQ2_XXS` (8.5 GB) + `DFlash2 Q8` (0.54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q8_0` | **128K** | Max context / `--vision` on 16 GB, or ~64K on 12 GB |

---

## T3 Code, OpenCode & Pi Integration

Once the server reaches `ready`, Inkling Station automatically registers the model (idempotently, with timestamped backups) under provider **`inkling`** and model slug **`inkling/inkling-2-mini`**:

- **OpenCode:** `~/.config/opencode/opencode.json`
- **Pi / T3 Code:** `~/.pi/agent/models.json` (Base URL `http://127.0.0.1:8001/v1`)

---

## Built-In Safeguards

1. **Automatic VRAM Context Fitting (`fit_context`)**: Measures real free VRAM before launch and shrinks the context window in 8K steps — or falls back to `q4_0/q4_0` KV — before OS GPU paging can degrade throughput.
2. **Mainline GGUF Layout Enforcement**: Always downloads `Mainline_Support/*.gguf_file` from `unsloth/Inkling-2-Mini-GGUF` (including the mainline DSpark file) and renames them to `.gguf`, avoiding Unsloth Studio layout mismatches and `markov_w1.weight has wrong shape` errors.
3. **SWA-1024 Prefix Cache Checkpoints**: Launches with `--cache-ram 8192 --ctx-checkpoints 32 --checkpoint-min-step 1024` so warm multi-turn agent tool calls reuse the prefix cache across sliding-window boundaries.
4. **Correct Inkling Sampling Defaults**: Configures `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 --jinja --reasoning on`.
5. **Vision Off by Default for Coding**: Saves ~640 MiB VRAM (`mmproj-F16.gguf`) for context and drafters; opt in anytime with `--vision`.

---

## CLI, Benchmarking & Building from Source

CLI examples (works identically with `Inkling-Station.exe`, `inkling-station`, or `python run-station.py`):

```powershell
Inkling-Station.exe --check                           # Show detected GPUs, relevance decision, backend & VRAM fit
Inkling-Station.exe --dry-run                         # Print resulting llama-server CLI & CUDA/Vulkan device pinning
Inkling-Station.exe --list-presets                    # List all presets with 16 GB & 32 GB VRAM budgets
Inkling-Station.exe --gpu 6800 --backend vulkan       # Pin a specific GPU and backend
Inkling-Station.exe --mock --preset q4xl-dflash2-32g  # Preview live dashboard UI without a GPU
Inkling-Station.exe --uninstall                       # Remove installed app & shortcuts (keeps models)
```

Benchmarking a running station (`http://127.0.0.1:8001`):

```powershell
python bench-inkling.py --label rtx5090-q4xl-dflash2 --ctx-probe 32768
python bench-inkling.py --label rx6800xt-iq3-dflash2 --ctx-probe 16384
```

Building the release executables from source:

- **Windows:** `.\build-exe.ps1 -Release` — runs unit tests, builds `dist\Inkling-Station-Setup-<version>.exe` + `.sha256` with PyInstaller.
- **Linux (or WSL2):** `python3 build-linux.py` — runs unit tests, downloads & SHA256-verifies standalone Python 3.12 + static AppImage runtime, builds `dist/Inkling-Station-<version>-x86_64.AppImage` + `.sha256`.
- **Optional Linux ROCm/HIP (`gfx1030`):** `./build-llamacpp-rocm-gfx1030.sh`, then launch with `--backend rocm --llama-bin ./bin/rocm-gfx1030/llama-server`.

## License

Inkling Station is licensed under the [MIT License](LICENSE).

This repository does not ship `llama.cpp` binaries or model weights; setup downloads them directly from GitHub and Hugging Face (see [MODELS.md](MODELS.md)). `llama.cpp` is MIT-licensed; [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) are Apache-2.0-licensed.
