#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PYEXE="${1:-python3}"
"$PYEXE" -m PyInstaller --noconfirm --clean --onedir --windowed --name StarfieldVoiceCloner \
  --collect-all faster_whisper --collect-all ctranslate2 --collect-all _soundfile_data \
  --collect-data librosa --collect-submodules librosa --collect-submodules numba \
  --hidden-import generate_voice --hidden-import finalize_audio --hidden-import common --hidden-import server_manager \
  --exclude-module torch --exclude-module torchaudio --exclude-module qwen_tts \
  qwen_gui.py
cp -f README.md dist/StarfieldVoiceCloner/
cp -f LICENSE dist/StarfieldVoiceCloner/
echo "Built: dist/StarfieldVoiceCloner/StarfieldVoiceCloner"
