# Checkpoints & Pins – Inkling 2 Mini (RX 6800 XT)

Alle Dateinamen, Revisionen und Bytegroessen wurden am **01.12.2026** gegen die Hugging-Face- und GitHub-APIs geprueft.
Weights und Binaries liegen nicht im Git-Repo und werden per `python run-station.py --setup` (oder im Dashboard) geladen;
`provision.py` schreibt dazu automatisch `models/download-provenance.json`.

## Runtime

| Komponente | Repo / Release | Pin | Asset |
|---|---|---|---|
| Inference-Engine | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp/releases/tag/b12905) | **`b12905`** | `llama-b12905-bin-win-vulkan-x64.zip` / `llama-b12905-bin-ubuntu-vulkan-x64.tar.gz` |

Warum mindestens `b12905` (enthält alle vier relevanten Merges):
- **PR #32694:** `inkling2_loop`-Architektur (24 physische → 48 logische Layer)
- **PR #32704:** NVFP4-Scale-Fix im 2. und 3. Loop-Durchlauf (ohne Fix Perplexity ~130 statt 7,65)
- **PR #32218:** Mainline-DSpark-Support (`--spec-type draft-dspark`, gemergt 24.11.2026)
- **PR #33073:** Inkling-2-DFlash2-Support (`--spec-type draft-dflash2`, gemergt 26.11.2026)

## Target-Modelle (`unsloth/Inkling-2-Mini-GGUF`)

Revision: **`8078d149286eec7193795413b9e0643da6d11fa1`**

> **Wichtig:** Fuer Mainline `llama.cpp` muessen zwingend die Dateien aus **`Mainline_Support/*.gguf_file`** geladen
> und lokal zu `.gguf` umbenannt werden. Die Dateien im Repo-Root nutzen Unsloths eigenes Looped-Layout fuer Unsloth Studio.
> `provision.py` uebernimmt das automatisch.

| Remote-Pfad | Lokaler Dateiname | Groesse | Rolle / Preset |
|---|---|---:|---|
| `Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file` | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,66 GB | **Default 16 GB** (`iq3-dflash2`, `iq3-dflash2-q8`, `iq3-dspark`) |
| `Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 13,63 GB | Maximale 3-Bit-Qualitaet (`q3xl-ngram`) |
| `Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file` | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,49 GB | 128K-Kontext / Vision auf 16 GB (`iq2-128k-dflash2`) |
| `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,63 GB | Referenz >= 24 GB (`q4xl-dflash2-32g`) |
| `mmproj-F16.gguf` | `mmproj-F16.gguf` | 639 MB | Optionaler Vision-Projektor (`--vision`) |

## Speculative-Decoding-Drafter

| Drafter | Hugging Face Repo | Revision | Remote-Pfad | Groesse | Spec-Flag |
|---|---|---|---|---:|---|
| **DFlash2 Q4** *(Default)* | [`maternion/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) | `99bde2f1a9da85b636037de946040c4c98623f08` | `Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf` | 300 MB | `ngram-mod,draft-dflash2` |
| **DFlash2 Q8** | [`maternion/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) | `99bde2f1a9da85b636037de946040c4c98623f08` | `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` | 538 MB | `ngram-mod,draft-dflash2` |
| **DSpark Q8** | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `8078d149286eec7193795413b9e0643da6d11fa1` | `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` | 504 MB | `ngram-mod,draft-dspark` |

> **DSpark-Hinweis:** Die Root-Datei `dspark-Inkling-2-Mini-Q8_0.gguf` nutzt das alte Format und bricht unter Mainline `b12905`
> mit `markov_w1.weight has wrong shape` ab. Immer die `Mainline_Support/`-Fassung verwenden.
