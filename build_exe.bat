@echo off
rem Builds dist\StarfieldVoiceCloner\StarfieldVoiceCloner.exe via Nuitka (native C/C++ standalone)
cd /d "%~dp0"
set PYTHONUTF8=1
call "%~dp0_env.bat" || exit /b 1
if exist "dist\StarfieldVoiceCloner" rmdir /s /q "dist\StarfieldVoiceCloner"
if exist "build_nuitka" rmdir /s /q "build_nuitka"
"%PYEXE%" -m pip install nuitka ordered-set zstandard
"%PYEXE%" -m nuitka --standalone --assume-yes-for-downloads ^
  --windows-console-mode=disable ^
  --enable-plugin=pyqt6 ^
  --include-module=generate_voice --include-module=finalize_audio --include-module=common --include-module=server_manager --include-module=postprocess ^
  --include-package=faster_whisper --include-package=ctranslate2 --include-package=librosa --include-package=numba --include-package=soundfile ^
  --include-package-data=faster_whisper --include-package-data=librosa --include-package-data=soundfile ^
  --nofollow-import-to=torch --nofollow-import-to=torchaudio --nofollow-import-to=qwen_tts ^
  --output-dir=build_nuitka ^
  --output-filename=StarfieldVoiceCloner.exe ^
  qwen_gui.py
if errorlevel 1 ( echo Build failed. & exit /b 1 )
mkdir "dist\StarfieldVoiceCloner"
xcopy /e /i /y "build_nuitka\qwen_gui.dist\*" "dist\StarfieldVoiceCloner\" >nul
if not exist "dist\StarfieldVoiceCloner\StarfieldVoiceCloner.exe" exit /b 1
copy /y README.md dist\StarfieldVoiceCloner\ >nul
copy /y LICENSE dist\StarfieldVoiceCloner\ >nul
echo Built: dist\StarfieldVoiceCloner\StarfieldVoiceCloner.exe
