# Changelog

## 2026-12-12 — v1.1.0

### Added
- **Windows Game File Post-Processing (`.wem` & `.ffxanim`):** Added `postprocess.py` and GUI integration to automatically convert finalized 32 kHz mono WAV dialogue lines into Starfield-ready `.wem` audio (via `WwiseConsole.exe`) and `.ffxanim` lip-sync files (via `CreationKit.exe -GenerateLips` or `LipGenerator.exe` + `ffxc.exe`).
- **Multi-Platform Console Profiles (`PC / Xbox / PS5`):** Added target platform selector (`Windows`, `XboxCreation`, `PS5Creation`) leveraging Starfield's official Wwise project conversion presets for PC, Xbox Series X|S, and PlayStation 5.
- **Parallel Multi-Core `ffxc.exe` Lip-Sync Compiler:** Split `.animset` compilation across CPU threads (`ThreadPoolExecutor`) with live batch progress logging, dramatically reducing lip-sync build times for large dialogue sets.
- **VRAM Guard:** Added pre-allocation VRAM check to safely prevent out-of-memory crashes on low-VRAM GPUs.

### Changed
- **GPU Batch Default:** Increased default PyTorch GPU batch size from `4` to `10` for higher out-of-the-box throughput on dedicated GPUs.
- **Documentation:** Updated `README.md`, `CHANGELOG.md`, and streamlined guides with GitHub Wiki links.

## - 2026-11-29

### Added
- **Standalone Releases (`llama-server` Edition):** Added automated GitHub Actions CI/CD workflow (`.github/workflows/build.yml`) and Linux PyInstaller build script (`build_linux.sh`) producing standalone Windows (`x64`) and Linux (`x64`) archives without requiring Python or PyTorch.
- **Experimental Portable Windows RDNA2 ROCm Build:** Added `build-rdna2.yml` workflow bundling TheRock ROCm 7.x PyTorch and `rocblas` kernels (`gfx1031`) with `Launch_RDNA2.bat` for AMD Radeon RX 6000 series GPUs.
- **Documentation:** Clarified feature and performance differences between the standalone `llama-server` edition and the full PyTorch (ROCm / CUDA) installation in `README.md`.

## 2026-11-28

### Added
- Added Linux GPU auto-detection and launch support for AMD ROCm and NVIDIA CUDA.
- Added `launcher.sh` for automatic GPU detection, virtual-environment setup, and GUI startup.
- Added detailed Linux launcher documentation in `LINUX_LAUNCHER.md`.
- Added an installation and usage note for GPU-aware Linux launchers to `README.md`.

### Changed
- Updated `run.sh` with NVIDIA and AMD GPU detection and an RDNA2 ROCm compatibility override.
- Updated the Linux documentation with CUDA, ROCm, and CPU setup instructions.
- Reworked the README to reflect the current GUI implementation, voice modes, launch flow, and output layout.

### Fixed
- Added clearer launcher behavior and troubleshooting documentation for missing virtual environments and GPU configuration.

## 2026-11-26

### Added
- Expanded Windows and Linux installation, usage, GPU, build, command-line, environment, and troubleshooting documentation.
- Added detailed Slovak documentation and usage guidance.

### Changed
- Reworked the original README to match the current implementation.
- Updated Windows launch and executable-build documentation.

## 2026-11-23

### Added
- Added a GUI screenshot to the README.
- Added or expanded the Slovak summary.

### Fixed
- Fixed copyright formatting in `LICENSE`.
- Updated the copyright holder in `LICENSE`.

## 2026-11-23 — Initial release

### Added
- Added the initial release of Starfield Voice Cloner.
- Added voice cloning, voice design, preset-speaker, Creation Kit export, audio output, GPU, and GUI workflows.
