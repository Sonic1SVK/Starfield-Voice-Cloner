# Starfield Voice Cloner

Voice new or missing **Starfield** dialogue locally with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). Load a dialogue export from the Creation Kit, choose a mod/plugin and character, select a voice mode, and press **Start**. The Qt GUI generates, checks and finalises the audio while keeping output separated by mod and `VOICE TYPE`.

- Windows and Linux; NVIDIA CUDA, AMD ROCm, or CPU (PyTorch).
- Three voice modes: clone a reference WAV, design a voice then clone it, or use a preset speaker with CK emotions.
- Models and llama.cpp files are downloaded when needed; no model binaries are included in this repository.
- The GUI is available in **English and Slovak**. Change it with the **Language/Jazyk** selector.

> 🇸🇰 Slovenský prehľad je na konci ([Slovenčina](#slovenčina)).

---

<img width="1074" height="1057" alt="Starfield Voice Cloner GUI" src="https://github.com/user-attachments/assets/1b2d962c-ad6f-4d3b-bba2-4b262101540b" />

## Standalone Binaries (No Python Required)

Pre-built standalone packages are available on the **[Releases page](../../releases/latest)**:

**Security Check:** [🛡️ VirusTotal Scan — Clean (0 detections)](https://www.virustotal.com/gui/url/cd57b4c9a9d34f970389c955818c76e1bd785ae1e95d1e6375596295f33b015b/detection)

- **Windows (`x64` — `llama-server` edition):** `StarfieldVoiceCloner-Windows-x64.zip` — extract the entire folder and run `StarfieldVoiceCloner.exe` (supports Voice Modes **A** and **B-clone** via Vulkan/CUDA/CPU).
- **Linux (`x64` — `llama-server` edition):** `StarfieldVoiceCloner-Linux-x64.tar.gz` — extract and run `./StarfieldVoiceCloner/StarfieldVoiceCloner`.
- **Windows AMD Radeon RX 6000 / RDNA2 (`x64` — Experimental Portable ROCm Build):** [`StarfieldVoiceCloner-Windows-RDNA2.7z`](https://github.com) (629 MB) — extract with **7-Zip** and run **`Launch_RDNA2.bat`**. Bundles prebuilt TheRock ROCm 7.x PyTorch and `rocblas` (`gfx1031`) kernels with `HSA_OVERRIDE_GFX_VERSION=10.3.1` for the entire RX 6000 series (RX 6600 – RX 6950 XT) without requiring a system-wide ROCm/Python installation.

> **Performance & Edition Notes:**
> - **`llama-server` builds** work out of the box on almost any GPU/CPU, but inference is slower (~15 lines/min) and excludes Voice Mode **C** and **VoiceDesign** sample generation.
> - **Full PyTorch ROCm / CUDA (or the Experimental RDNA2 Portable Build on RX 6000):** Runs roughly **2.5–3× faster** (~40+ lines/min on RX 6700 XT) and unlocks all voice modes (**A**, **B**, and **C**).
> - **VRAM Protection & Minimum Requirements:** Built-in VRAM guard prevents hard crashes on low-VRAM GPUs (e.g., 1–2 GB integrated graphics) by safely blocking model allocation when memory is insufficient. At least **4–6 GB VRAM** (e.g., RX 580 8 GB via Vulkan, GTX 1660, or RX 6600+) is recommended for GPU acceleration; otherwise use CPU mode.

## Documentation & Guides (GitHub Wiki)

Full step-by-step guides have been organized into the **[Project Wiki](../../wiki)**:

- **[Home & Voice Modes (A / B / C)](../../wiki/Home)** — Overview, output layout, emotion mapping, and voice modes.
- **[Windows Installation & Portable Builds](../../wiki/Windows-Installation)** — Standalone `.exe`, Experimental RDNA2 ROCm `.7z`, and `INSTALL.bat` setup.
- **[Linux Installation](../../wiki/Linux-Installation)** — Python venv setup, AMD ROCm / NVIDIA CUDA wheels, and `launcher.sh`.
- **[Creation Kit & GUI Workflow](../../wiki/Creation-Kit-and-GUI-Workflow)** — Exporting dialogue from CK, reference audio, and GPU performance settings.
- **[CLI, Environment & Troubleshooting](../../wiki/CLI-and-Troubleshooting)** — Command-line usage, environment variables, and fixes.
- **[🇸🇰 Slovenský návod](../../wiki/Slovensky-Navod)** — Stručný prehľad a postup v slovenčine.

## Responsible Use & License

Only clone voices you are authorised to use. Respect Bethesda/Microsoft terms, voice actors' rights, and local laws. Do not redistribute extracted game audio or imitate real people's voices without permission. Licensed under the **MIT License**; models and game assets have separate licences. This project is not affiliated with Bethesda, AMD, NVIDIA, or Alibaba.

## Documentation & Guides (GitHub Wiki)

Detailed guides and documentation have been moved to the **[Project Wiki](../../wiki)**, covering voice modes, installation steps for Windows and Linux, GUI workflows, troubleshooting, and Slovak instructions. Please refer to the [GitHub Wiki](../../wiki) for complete information.

## Responsible Use & License

Only clone voices you are authorised to use. Respect Bethesda/Microsoft terms, voice actors' rights, and local laws. Licensed under the **MIT License**; models and game assets have separate licences.
