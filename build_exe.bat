@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set "PYEXE=D:\Starfield-Voice-Cloner\.venv\Scripts\python.exe"
if exist "dist\StarfieldVoiceCloner" rmdir /s /q "dist\StarfieldVoiceCloner"
if exist "build_nuitka" rmdir /s /q "build_nuitka"
"%PYEXE%" -m nuitka --standalone --assume-yes-for-downloads --windows-console-mode=disable --enable-plugin=pyside6 --include-module=generate_voice --include-module=finalize_audio --include-module=common --include-module=server_manager --include-module=postprocess --include-package=faster_whisper --include-package=ctranslate2 --include-package=librosa --include-module=soundfile --include-package=_soundfile_data --include-package-data=faster_whisper --include-package-data=librosa --include-package-data=_soundfile_data --nofollow-import-to=torch --nofollow-import-to=torchaudio --nofollow-import-to=qwen_tts --nofollow-import-to=scipy --nofollow-import-to=numba --nofollow-import-to=llvmlite --nofollow-import-to=huggingface_hub --nofollow-import-to=transformers --nofollow-import-to=onnxruntime --nofollow-import-to=sympy --nofollow-import-to=sklearn --nofollow-import-to=matplotlib --nofollow-import-to=unittest --nofollow-import-to=doctest --lto=no --output-dir=build_nuitka --output-filename=StarfieldVoiceCloner.exe qwen_gui.py
if errorlevel 1 exit /b 1
mkdir "dist\StarfieldVoiceCloner"
xcopy /e /i /y "build_nuitka\qwen_gui.dist\*" "dist\StarfieldVoiceCloner\" >nul
"%PYEXE%" -c "import shutil, pathlib, scipy, numba, llvmlite, huggingface_hub, onnxruntime; dst=pathlib.Path('dist/StarfieldVoiceCloner'); [shutil.copytree(pathlib.Path(m.__file__).parent, dst/m.__name__, dirs_exist_ok=True) for m in (scipy, numba, llvmlite, huggingface_hub, onnxruntime)]"
copy /y *.py dist\StarfieldVoiceCloner\ >nul
copy /y README.md dist\StarfieldVoiceCloner\ >nul
copy /y LICENSE dist\StarfieldVoiceCloner\ >nul
powershell -NoProfile -Command "Compress-Archive -Path 'dist\StarfieldVoiceCloner' -DestinationPath 'StarfieldVoiceCloner-Windows-x64.zip' -Force"
echo HOTOVO!
