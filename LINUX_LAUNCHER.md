# Linux GPU-aware launcher (`run.sh`)

From the repository directory, start the application with:

```bash
./run.sh
```

If needed, make the script executable once with `chmod +x run.sh`, or run it with `bash run.sh`.

`run.sh` is a launcher, not an installer. It changes to the repository directory, detects the GPU vendor, activates an existing Python virtual environment, and starts `qwen_gui.py`, forwarding any extra arguments. It does not install PyTorch, ROCm, CUDA, or project dependencies.

## GPU auto-detection

The launcher first checks whether `nvidia-smi` is available and working. If so, it identifies the system as NVIDIA and leaves CUDA setup to the installed PyTorch build. If not, it checks for `/dev/kfd` or an AMD/ATI/Radeon device reported by `lspci`. When AMD is detected, it exports:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0
```

This is a ROCm compatibility override intended for RDNA2 GPUs (such as RX 6000-series cards); it is not ROCm auto-installation and does not install or select a PyTorch wheel/index. ROCm-enabled PyTorch and a compatible ROCm runtime must already be installed in the virtual environment. The override cannot provide GPU kernels absent from that installed runtime. If no GPU vendor is detected, the launcher continues without a GPU-specific override.

For supported-device details and troubleshooting, see the [Linux installation instructions](README.md#linux-installation), especially the AMD Radeon ROCm subsection. The GUI also provides AMD ROCm override controls and a **Test GPU** action.

## Virtual environment and startup

The launcher activates an existing environment in this order:

1. `venv/`
2. `.venv/`

If neither environment exists, it prints instructions and exits. Create and populate the environment first, following the [Linux installation instructions](README.md#linux-installation). Install the appropriate PyTorch build before the project requirements so pip does not replace it with an incompatible build.

After activation, the launcher runs:

```bash
python qwen_gui.py "$@"
```

The GUI manages its TTS server internally for supported llama-server configurations; `run.sh` itself does not start the server.

## Troubleshooting

- **No virtual environment found:** create `venv/` or `.venv/` in the repository directory and install PyTorch and project dependencies as described in the README.
- **AMD detected but the GPU is unavailable:** confirm that the environment contains a ROCm-enabled PyTorch build compatible with the GPU and Linux distribution; on Linux, also check `/dev/kfd` and `video`/`render` permissions. Try the GUI's **Test GPU** and ROCm override controls.
- **NVIDIA detected but the GPU is unavailable:** check that `nvidia-smi` works and that the installed PyTorch CUDA build is compatible with the driver.
- **Wrong vendor selected:** a working `nvidia-smi` check takes precedence. AMD detection is attempted only if NVIDIA detection fails.
