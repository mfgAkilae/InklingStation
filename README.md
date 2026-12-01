# Inkling Station · Inkling 2 Mini auf AMD RX 6800 XT (16 GB)

Eigenstaendige Coding-Engine fuer eine **AMD Radeon RX 6800 XT (`gfx1030`, 16 GB GDDR6, 512 GB/s)** auf Basis von
**`llama.cpp` (`b12905`)** und **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** –
mit demselben Interface wie [`mfgAkilae/QwenStation`](https://github.com/mfgAkilae/QwenStation), aber **nativ auf Windows (Vulkan, ohne WSL2)** und **Linux (Vulkan oder ROCm/HIP `gfx1030`)**.

---

## Warum genau Inkling 2 Mini auf einer RX 6800 XT?

| Eigenschaft | Bedeutung fuer 16 GB / RDNA 2 |
|---|---|
| **26,4B MoE · 3,4B physisch / 5,4B effektiv (3×-Loop)** | Passt als 3-Bit-Dynamic-Quant (`UD-IQ3_XXS`, 11,66 GB) komplett in 16 GB VRAM und liest pro Token deutlich weniger Gewichte als ein dichtes 27B-Modell. |
| **20× SWA-1024 + 4× Global Attention (GQA 8 Heads)** | Nur 8 der 48 logischen Layer halten vollen Langkontext (~13,6 KB/Token bei `q8_0/q4_0` KV → **64K Kontext ≈ 0,86 GiB KV**). |
| **Winzige DFlash2- & DSpark-Drafter (300–538 MB)** | Block-Diffusion (`draft-dflash2`, 5 SWA-2048-Layer) oder Markov-Head (`draft-dspark`), in `b12905` **kombinierbar mit `ngram-mod`** (0 MB Extra-VRAM, extrem stark bei Code-Edits). |
| **Volle Reasoning-Kontrolle & Tool-Calling** | Das native Jinja-Template unterstuetzt alle 7 Stufen (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) und harmoniert direkt mit **OpenCode**, **Pi** und **T3 Code**. |

---

## Presets (16-GB-VRAM-Budget)

| Preset | Target + Drafter | Spec-Stack | KV-Cache | Zielkontext | Einsatz |
|---|---|---|---:|---:|---|
| **`iq3-dflash2`** *(Default)* | `UD-IQ3_XXS` (11,7 GB) + `DFlash2 Q4` (0,3 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q4_0` | **64K** | Bester Allrounder fuer 16 GB |
| `iq3-dflash2-q8` | `UD-IQ3_XXS` (11,7 GB) + `DFlash2 Q8` (0,54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q4_0` | **48K** | Verlustfreier Q8-Drafter |
| `iq3-dspark` | `UD-IQ3_XXS` (11,7 GB) + `DSpark Q8` (0,50 GB) | `ngram-mod,draft-dspark` (`n_max=5`) | `q8_0/q4_0` | **48K** | A/B-Alternative zu DFlash2 |
| `q3xl-ngram` | `UD-Q3_K_XL` (13,6 GB) + *kein Drafter* | `ngram-mod` (0 MB VRAM) | `q8_0/q4_0` | **32K** | Hoechste 3-Bit-Qualitaet in 16 GB |
| `iq2-128k-dflash2` | `UD-IQ2_XXS` (8,5 GB) + `DFlash2 Q8` (0,54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q8_0` | **128K** | Maximaler Kontext / optional `--vision` |
| `q4xl-dflash2-32g` | `UD-Q4_K_XL` (17,6 GB) + `DFlash2 Q8` (0,54 GB) | `ngram-mod,draft-dflash2` (`n_max=7`) | `q8_0/q8_0` | **128K** | Referenz fuer ≥24-GB-Karten (z. B. 5090) |

---

## Schnellstart

### 1. Windows (RX 6800 XT · nativ Vulkan, kein WSL2)

```powershell
# Presets & 16-GB-VRAM-Budget ansehen
python run-station.py --list-presets

# Einmalig llama.cpp b12905 (Vulkan) + Target (Mainline_Support) + DFlash2-Drafter laden
python run-station.py --setup --preset iq3-dflash2

# Station starten (Dashboard auf http://127.0.0.1:8011, API auf http://127.0.0.1:8001/v1)
.\START-INKLING.cmd
```

Alternativ direkt `.\START-INKLING.cmd` doppelklicken und im Dashboard auf **Setup & Laden** klicken.

### 2. Linux (RX 6800 XT · Vulkan oder eigenes ROCm/HIP `gfx1030`)

Vulkan laeuft direkt ueber `python3 run-station.py --setup`. Fuer maximalen Prefill unter Linux mit installiertem ROCm:

```bash
./build-llamacpp-rocm-gfx1030.sh
python3 run-station.py --setup --preset iq3-dflash2
python3 run-station.py --backend rocm --llama-bin ./bin/rocm-gfx1030/llama-server
```

### 3. OpenCode, Pi & T3 Code

Beim Start registriert die Station das Modell automatisch (idempotent, mit Backup) unter dem Provider **`inkling-amd`**
und der Model-ID **`inkling-2-mini`**:
- **OpenCode:** `~/.config/opencode/opencode.json`
- **Pi / T3 Code:** `~/.pi/agent/models.json` (Base-URL `http://127.0.0.1:8001/v1`)

---

## Eingebaute Schutzmechanismen (Lessons Learned aus der 5090-Station)

1. **Strenges VRAM-Context-Fitting (`fit_context`)**: Misst das real freie VRAM vor dem Start (Windows: 64-Bit-Registry `qwMemorySize` + WDDM-Performance-Counter statt ueberlaufendem 32-Bit-`AdapterRAM`; Linux: `amdgpu`-sysfs) und verkleinert bei Bedarf automatisch das Kontextfenster in 8K-Schritten bzw. wechselt auf `q4_0/q4_0`-KV, bevor Windows-Paging zuschlaegt.
2. **Mainline-Layout statt Unsloth-Root**: Laedt automatisch `Mainline_Support/*.gguf_file` und benennt zu `.gguf` um; fuer DSpark ebenfalls die Mainline-Datei (verhindert `markov_w1.weight has wrong shape`).
3. **SWA-1024 Prefix-Cache-Checkpoints im Host-RAM**: `--cache-ram 8192 --ctx-checkpoints 32 --checkpoint-min-step 1024`, damit warme Tool-Turns nicht wegen des 1.024er Sliding-Windows komplett neu prefillen.
4. **Richtiges Inkling-Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 --jinja --reasoning on`.
5. **Vision im Coding-Default aus**: Spart ~640 MiB VRAM (`mmproj-F16.gguf`) fuer Kontext + Drafter; per `--vision` jederzeit zuschaltbar.

---

## Messen & Verifizieren auf der RX 6800 XT

Sobald die Station laeuft (`http://127.0.0.1:8001`), fuehrt der Benchmark-Harness einen kompletten A/B-Durchlauf aus
(Sanity/Loop-Pruefung, Short Code Decode, Code-Edit/Refactoring mit `ngram-mod + DFlash2`, Cold Prefill + Warm Tool-Turn):

```powershell
python bench-inkling.py --label rx6800xt-iq3-dflash2 --ctx-probe 16384
```

Zum A/B-Testen gegen **ohne Spec-Decode** oder **DSpark**:

```powershell
python run-station.py --preset iq3-dflash2 --no-spec --no-browser
python bench-inkling.py --label rx6800xt-iq3-nospec --ctx-probe 16384
```

---

## Entwicklung, Tests & Windows-EXE (auch ohne 6800 XT)

```powershell
python run-station.py --mock                 # QwenStation-Interface mit simulierter RX 6800 XT
python run-station.py --dry-run              # Vollstaendige llama-server-Kommandozeile anzeigen
python run-station.py --check                # GPU-, Installations- & VRAM-Fit-Status als JSON
python -m unittest discover -s tests -v      # Automatisierte Unit- & Integrationstests
.\build-exe.ps1 -Release                     # dist\Inkling-Station-Setup-<version>.exe + SHA256
```

Beim Start oeffnet sich das Dashboard wie bei **Qwen Station** als eigenes App-Fenster (Edge/Chrome `--app`),
zeigt beim ersten Lauf das gefuehrte Setup (Ordnerwahl, Download-Fortschritt mit MB/s & Restzeit) und
beendet den Server beim Schliessen des Fensters automatisch (`--keep` laesst ihn weiterlaufen).

## Status / Offene Hardware-Abnahme

Auf dem Entwicklungsrechner steckt eine RTX 5090 + RTX 3080 Ti (keine RX 6800 XT). Alle Unit-Tests, GPU-Counter-Abfragen,
Download-URLs/Pins (`b12905`, HF-SHAs) und der Mock-Server sind lokal verifiziert; die realen `tok/s`- und TTFT-Werte fuer
die Presets `iq3-dflash2` vs. `iq3-dspark` vs. `q3xl-ngram` stehen fuer den ersten Lauf auf der echten RX 6800 XT noch aus.

## Lizenz

Inkling Station steht unter der [MIT-Lizenz](LICENSE).

Das Repo liefert weder `llama.cpp` noch Modellgewichte aus; das Setup laedt sie von GitHub bzw. Hugging Face herunter
(siehe [MODELLE.md](MODELLE.md)). `llama.cpp` steht unter MIT, [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
und [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) unter Apache 2.0.
