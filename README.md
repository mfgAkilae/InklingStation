# Inkling Station

Fast local coding engine and live dashboard for **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B Looped MoE, 3.4B physical / 5.4B effective active parameters), powered by **`llama.cpp` (`b12905`)** with stacked speculative decoding (**`ngram-mod` + DFlash2 / DSpark**).

Built with the same live dashboard experience as [`mfgAkilae/QwenStation`](https://github.com/mfgAkilae/QwenStation), running natively on **Windows and Linux (no WSL2 required)** across both:

- **NVIDIA RTX 5090 (32 GB · CUDA 13.5 / Blackwell SM120)** — auto-selects `cuda`, downloads `llama.cpp b12905` + bundled `cudart`, and defaults to `q4xl-dflash2-32g` (up to **262K** context) or near-lossless `q8xl-dflash2-32g`.
- **AMD Radeon RX 6800 XT (16 GB · Vulkan or Linux ROCm/HIP `gfx1030`)** — auto-selects `vulkan`, downloads `llama.cpp b12905`, and defaults to `iq3-dflash2` (up to **64K** context in 16 GB VRAM).
- **12 GB GPUs (e.g. RTX 3080 Ti)** — supported via `iq2-128k-dflash2` with automatic VRAM context fitting.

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

When no `--preset` is specified, Inkling Station inspects your detected GPU and automatically chooses `q4xl-dflash2-32g` (>= 24 GB VRAM), `iq3-dflash2` (16 GB VRAM), or `iq2-128k-dflash2` (12 GB VRAM).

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

## Quick Start

Requires **Python 3.10+** (standard library only — zero `pip` dependencies to run the station).

### 1. Guided Setup & Launch (Windows & Linux)

```powershell
# Inspect detected GPU, backend, presets and VRAM fit across 16 GB / 32 GB
python run-station.py --list-presets
python run-station.py --check

# One-time setup: downloads pinned llama.cpp b12905 (CUDA 13.5 + cudart on NVIDIA, Vulkan on AMD)
# plus the verified Mainline_Support GGUF target & drafter for your GPU's default preset
python run-station.py --setup

# Start Inkling Station (dashboard on http://127.0.0.1:8011, OpenAI API on http://127.0.0.1:8001/v1)
.\START-INKLING.cmd
```

You can also double-click `START-INKLING.cmd` directly — on first launch the dashboard opens in its own standalone window and guides you through folder selection and downloading with live MB/s and ETA progress.

### 2. Multi-GPU Hosts & Manual Overrides

On systems with multiple GPUs (for example, an RTX 5090 alongside an RTX 3080 Ti or an integrated GPU), Inkling Station picks the strongest discrete GPU by default and pins `llama-server` exclusively to it (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<idx>`, `--split-mode none --main-gpu 0`).

```powershell
# Target a specific GPU / backend / preset explicitly
python run-station.py --gpu "5090" --backend cuda --preset q8xl-dflash2-32g
python run-station.py --gpu "6800" --backend vulkan --preset iq3-dflash2
```

### 3. Linux Native ROCm / HIP Build (`gfx1030`, Optional)

Vulkan works out of the box on Linux via `python3 run-station.py --setup`. If you have ROCm installed and want a dedicated `gfx1030` build for maximum long-context prefill on RX 6800 XT:

```bash
./build-llamacpp-rocm-gfx1030.sh
python3 run-station.py --setup --preset iq3-dflash2
python3 run-station.py --backend rocm --llama-bin ./bin/rocm-gfx1030/llama-server
```

### 4. T3 Code, OpenCode & Pi Integration

Once the server reaches `ready`, Inkling Station automatically registers the model (idempotently, creating timestamped backups before modifying existing configs) under provider **`inkling`** and model slug **`inkling/inkling-2-mini`**:

- **OpenCode:** `~/.config/opencode/opencode.json`
- **Pi / T3 Code:** `~/.pi/agent/models.json` (Base URL `http://127.0.0.1:8001/v1`)

---

## Built-In Safeguards

1. **Automatic VRAM Context Fitting (`fit_context`)**: Reads real free VRAM before launch (`nvidia-smi` for NVIDIA; 64-bit Windows registry `qwMemorySize` + WDDM counters or Linux `amdgpu` sysfs for AMD) and shrinks the context window in 8K steps — or falls back to `q4_0/q4_0` KV — before OS GPU paging can tank throughput.
2. **Mainline GGUF Layout Enforcement**: Automatically fetches `Mainline_Support/*.gguf_file` from `unsloth/Inkling-2-Mini-GGUF` (including the mainline DSpark file) and renames them to `.gguf`, avoiding Unsloth Studio layout mismatches and `markov_w1.weight has wrong shape` errors.
3. **SWA-1024 Prefix Cache Checkpoints**: Launches with `--cache-ram 8192 --ctx-checkpoints 32 --checkpoint-min-step 1024` so warm multi-turn agent tool calls hit the prefix cache instead of re-prefilling across sliding-window boundaries.
4. **Correct Inkling Sampling Defaults**: Configures `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 --jinja --reasoning on`.
5. **Vision Off by Default for Coding**: Saves ~640 MiB VRAM (`mmproj-F16.gguf`) for context and drafters; opt in anytime with `--vision`.

---

## Benchmarking

With the station running on `http://127.0.0.1:8001`, run the included 4-part coding benchmark (sanity/loop check, short code generation, code-edit refactor for `ngram-mod + DFlash2/DSpark`, and cold prefill + warm prefix-cache follow-up):

```powershell
# RTX 5090 example
python bench-inkling.py --label rtx5090-q4xl-dflash2 --ctx-probe 32768

# RX 6800 XT example
python bench-inkling.py --label rx6800xt-iq3-dflash2 --ctx-probe 16384

# A/B comparison without speculative decoding
python run-station.py --preset iq3-dflash2 --no-spec --no-browser
python bench-inkling.py --label rx6800xt-iq3-nospec --ctx-probe 16384
```

Results are saved as both JSON and Markdown reports under `logs/`.

---

## Development, Tests & Standalone Windows `.exe`

```powershell
python run-station.py --mock                              # Live dashboard UI with simulated RX 6800 XT
python run-station.py --mock --preset q4xl-dflash2-32g    # Live dashboard UI with simulated RTX 5090
python run-station.py --dry-run                           # Print exact llama-server CLI & CUDA/ROCm env vars
python run-station.py --check                             # JSON status of GPU, backend, install & VRAM fit
python -m unittest discover -s tests -v                   # Automated unit & integration tests
.\build-exe.ps1 -Release                                  # Build dist\Inkling-Station-Setup-<version>.exe + SHA256
```

By default, closing the standalone Edge/Chrome `--app` window shuts down `llama-server` cleanly via `/api/bye`; pass `--keep` to leave the server running in the background.

## License

Inkling Station is licensed under the [MIT License](LICENSE).

This repository does not ship `llama.cpp` binaries or model weights; setup downloads them directly from GitHub and Hugging Face (see [MODELS.md](MODELS.md)). `llama.cpp` is MIT-licensed; [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) are Apache-2.0-licensed.
