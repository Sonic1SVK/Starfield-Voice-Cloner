#!/usr/bin/env bash
# Linux / macOS launcher: auto-detects GPU, activates the virtual environment, and starts the GUI.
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
# Virtual environment activation
# ---------------------------------------------------------------------------
if [ -f venv/bin/activate ]; then
    source venv/bin/activate
elif [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
else
    echo "No virtual environment found (venv/ or .venv/)."
    echo "Create one first:  /usr/bin/python3.12 -m venv .venv && source .venv/bin/activate"
    echo "Then install PyTorch for your hardware and: pip install -r requirements.txt  (see README.md)"
    exit 1
fi

exec python qwen_gui.py "$@"
