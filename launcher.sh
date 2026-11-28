#!/usr/bin/env bash
# GPU-aware launcher for Kubuntu / Linux with AMD or NVIDIA GPUs.
# Auto-detects GPU type, sets appropriate environment variables, activates .venv, and starts the GUI.
set -e

cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# GPU auto-detection (AMD ROCm vs NVIDIA CUDA)
# ---------------------------------------------------------------------------
GPU_TYPE="unknown"

if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    GPU_TYPE="nvidia"
elif [ -e /dev/kfd ] || lspci 2>/dev/null | grep -iqE 'amd|ati|radeon'; then
    GPU_TYPE="amd"
fi

case "$GPU_TYPE" in
    amd)
        # AMD ROCm compatibility for RDNA2 GPUs (RX 6000 series, gfx103x)
        export HSA_OVERRIDE_GFX_VERSION=10.3.0
        echo "Detected AMD GPU — using ROCm PyTorch index."
        ;;
    nvidia)
        echo "Detected NVIDIA GPU — using CUDA PyTorch index."
        ;;
    *)
        echo "GPU type unknown; proceeding without GPU-specific overrides."
        ;;
esac

# ---------------------------------------------------------------------------
# Virtual environment setup & activation
# ---------------------------------------------------------------------------
if [ ! -f .venv/bin/activate ]; then
    echo "Virtual environment not found (.venv/)."
    echo "Creating one with /usr/bin/python3.12 ..."
    /usr/bin/python3.12 -m venv .venv
fi

source .venv/bin/activate

# Start the GUI (it manages server_manager.py internally)
exec python qwen_gui.py "$@"
