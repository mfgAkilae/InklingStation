# Checkpoints & Pinned Artifacts — Inkling 2 Mini

All filenames, Hugging Face commit revisions, and exact byte sizes were verified on **2026-12-02** against the GitHub and Hugging Face APIs (and GGUF v3 binary headers).
Model weights and `llama.cpp` binaries are not committed to Git. Launch Inkling Station (or run `Inkling-Station --setup`) to choose a GPU-tailored model before downloading; `provision.py` automatically records every downloaded file in `models/download-provenance.json`.

## Runtime (`ggml-org/llama.cpp`)

Pinned tag: **[`b12905`](https://github.com/ggml-org/llama.cpp/releases/tag/b12905)**

| Backend | Platform | Assets | Local directory |
|---|---|---|---|
| **CUDA 13.5** *(NVIDIA RTX 5090 / SM120+)* | Windows x64 | `llama-b12905-bin-win-cuda-13.5-x64.zip` + `cudart-llama-bin-win-cuda-13.5-x64.zip` | `bin/b12905-cuda/` |
| **CUDA 13.5** *(NVIDIA RTX 5090 / SM120+)* | Linux x64 | `llama-b12905-bin-ubuntu-cuda-13.5-x64.tar.gz` + `cudart-llama-b12905-bin-ubuntu-cuda-13.5-x64.tar.gz` | `bin/b12905-cuda/` |
| **Vulkan** *(AMD RX 6800 XT / universal)* | Windows x64 | `llama-b12905-bin-win-vulkan-x64.zip` | `bin/b12905-vulkan/` |
| **Vulkan** *(AMD RX 6800 XT / universal)* | Linux x64 | `llama-b12905-bin-ubuntu-vulkan-x64.tar.gz` | `bin/b12905-vulkan/` |
| **ROCm / HIP** *(optional AMD `gfx1030`)* | Linux x64 | Built from source at `b12905` via `./build-llamacpp-rocm-gfx1030.sh` | `bin/rocm-gfx1030/` |

> **Why `b12905` or newer is required:**
> - **PR #32694:** `inkling2_loop` architecture support (24 physical layers -> 48 logical layers)
> - **PR #32704:** NVFP4 scale fix across loop iterations 2 and 3 (without it, perplexity collapses from ~7.65 to ~130)
> - **PR #32218:** Mainline DSpark speculative decoding (`--spec-type draft-dspark`)
> - **PR #33073:** Inkling 2 DFlash2 speculative decoding (`--spec-type draft-dflash2`)

## Official `ggml-org` Target Models (`ggml-org/Inkling-2-Mini-GGUF`)

Revision: **`0bdc580634ceac4c4d921f452777bf44228de9af`**

Official mainline `inkling2_loop` GGUF conversions published directly by `ggml-org`:

| Remote path | Local filename | Exact size | Presets |
|---|---|---:|---|
| `Inkling-2-Mini-NVFP4.gguf` | `Inkling-2-Mini-NVFP4.gguf` | 17.63 GB | **RTX 5090 / Blackwell Default** (`nvfp4-dflash2-32g`, original NVFP4 experts + Q8_0 attention, KLD 0.0029 vs BF16) |
| `Inkling-2-Mini-IQ4_NL.gguf` | `Inkling-2-Mini-IQ4_NL.gguf` | 17.63 GB | **24-32 GB Official imatrix** (`iq4nl-dflash2-24g`, 4-bit imatrix experts + Q8_0 attention) |

## Unsloth Mainline Target Models (`unsloth/Inkling-2-Mini-GGUF`)

Revision: **`8078d149286eec7193795413b9e0643da6d11fa1`**

> **Important:** Stock mainline `llama.cpp` requires the files under **`Mainline_Support/*.gguf_file`**, renamed locally to `.gguf`.
> The files in the repository root use Unsloth's custom looped layout for Unsloth Studio. `provision.py` handles this mapping automatically.

| Remote path | Local filename | Exact size | Presets |
|---|---|---:|---|
| `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.87 GB | **32 GB Max Quality** (`q8xl-dflash2-32g`) |
| `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.63 GB | **24-32 GB Balanced 4-Bit** (`q4xl-dflash2-32g`, `q4xl-dspark-32g`) |
| `Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file` | `Inkling-2-Mini-UD-IQ4_XS.gguf` | 15.73 GB | **24 GB Default** (`iq4xs-dflash2-24g`, RTX 4090 / 3090 / RX 7900 XTX) |
| `Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 13.63 GB | **16 GB Max 3-Bit Quality** (`q3xl-ngram`) |
| `Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file` | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.66 GB | **RX 6800 XT / 16 GB Default** (`iq3-dflash2`, `iq3-dflash2-q8`, `iq3-dspark`) |
| `Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.14 GB | **12 GB Default / 16 GB 128K** (`q2xl-dflash2-12g`) |
| `Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file` | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.49 GB | **Smallest 12 GB / 16 GB Vision** (`iq2-128k-dflash2`) |
| `mmproj-F16.gguf` | `mmproj-F16.gguf` | 639 MB | Optional multimodal vision projector (`--vision`) |

## Verified Cybersecurity & Uncensored Community Models (Apache-2.0)

Every community checkpoint below was verified via its GGUF v3 binary header (`general.architecture=inkling2_loop`, `context_length=1048576`, `vocab=200058`) so it works natively with stock `llama.cpp b12905` and `DFlash2` speculative decoding:

| Category | Hugging Face repo | Revision | Filename | Exact size | Presets |
|---|---|---|---|---:|---|
| **Cybersecurity** | [`sergiogmn/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) | `927509d8d084d9fd5db8fea347e66c67635c8ce5` | `Inkling-2-Mini-Cyber-IQ4_NL.gguf` | 17.63 GB | **24–32 GB Cybersecurity** (`cyber-iq4nl-32g`, surgical 0.0065% edit on 20 attention tensors) |
| **Cybersecurity** | [`Saiko016/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/Saiko016/Inkling-2-Mini-Cyber-GGUF) | `58d09292184760210236ac121fa324e0f698f1b7` | `inkling-cyber-UD-IQ3_XXS.gguf` | 11.61 GB | **16 GB Cybersecurity** (`cyber-iq3-16g`, 64K + DFlash2 Q4) |
| **Cybersecurity** | [`Saiko016/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/Saiko016/Inkling-2-Mini-Cyber-GGUF) | `58d09292184760210236ac121fa324e0f698f1b7` | `inkling-cyber-UD-Q2_K_XL.gguf` | 9.07 GB | **12 GB Cybersecurity** (`cyber-q2xl-12g`, 64–128K + DFlash2 Q4) |
| **Uncensored · Fast Think** | [`nokeepai/Inkling-2-Mini-Unbound-GGUF`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | `6b0dba38f61bee699689542ec2a9a82750f04341` | `Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf` | 17.78 GB | **24–32 GB Unbound v3.1** (`unbound-q4km-32g`, abliterated + Prime anti-overthink) |
| **Uncensored · High Precision** | [`nokeepai/Inkling-2-Mini-Unbound-GGUF`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | `6b0dba38f61bee699689542ec2a9a82750f04341` | `Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf` | 23.64 GB | **32 GB High Precision** (`unbound-q6k-32g`, near-lossless 6-bit + Prime anti-overthink) |
| **Uncensored · Fast Think** | [`nokeepai/Inkling-2-Mini-Unbound-GGUF`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | `6b0dba38f61bee699689542ec2a9a82750f04341` | `Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` | 13.26 GB | **16 GB Unbound v3.1** (`unbound-iq3m-16g`, Prime anti-overthink + ngram-mod) |
| **Uncensored** | [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | `08c8d66f208fc48bb0d801cd5374e38fc691cfd3` | `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` | 16.53 GB | **24–32 GB Uncensored** (`uncensored-q4k-32g`, compact Adaptive-Dynamic 4-bit) |
| **Uncensored** | [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | `08c8d66f208fc48bb0d801cd5374e38fc691cfd3` | `Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf` | 12.66 GB | **16 GB Uncensored** (`uncensored-iq3-16g`, 48K + DFlash2 Q4) |
| **Uncensored** | [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | `08c8d66f208fc48bb0d801cd5374e38fc691cfd3` | `Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf` | 8.67 GB | **12 GB Uncensored** (`uncensored-iq2-12g`, 64–128K + DFlash2 Q4) |

## Speculative Decoding Drafters

| Drafter | Hugging Face repo | Revision | Remote path | Exact size | Spec flag |
|---|---|---|---|---:|---|
| **DFlash2 BF16** | [`maternion/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) | `99bde2f1a9da85b636037de946040c4c98623f08` | `Inkling-2-Mini-DFlash2-Draft-BF16.gguf` | 1.00 GB | `ngram-mod,draft-dflash2` |
| **DFlash2 Q8** *(24-32 GB Default)* | [`maternion/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) | `99bde2f1a9da85b636037de946040c4c98623f08` | `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` | 538 MB | `ngram-mod,draft-dflash2` |
| **DFlash2 Q4** *(12-16 GB Default)* | [`maternion/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) | `99bde2f1a9da85b636037de946040c4c98623f08` | `Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf` | 300 MB | `ngram-mod,draft-dflash2` |
| **DSpark Q8** | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `8078d149286eec7193795413b9e0643da6d11fa1` | `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` | 504 MB | `ngram-mod,draft-dspark` |

> **DSpark compatibility note:** The root file `dspark-Inkling-2-Mini-Q8_0.gguf` uses the legacy Unsloth tensor layout and fails on mainline `b12905` with `markov_w1.weight has wrong shape`. Always use the `Mainline_Support/` copy (handled automatically by `provision.py`).
