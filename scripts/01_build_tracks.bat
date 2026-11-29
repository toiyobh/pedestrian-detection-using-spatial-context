@echo off
REM Step 1 (~1 min, CPU only): check python packages, parse JAAD + PIE annotations -> features\tracks_*.pkl
call "%~dp0_env.bat"
set L=%LOGS%\01_build_tracks.txt
echo ==== %DATE% %TIME% ==== > "%L%"
python -c "import torch,pandas,sklearn,pyarrow,cv2,transformers;print('pkgs ok', torch.__version__, pandas.__version__, sklearn.__version__, pyarrow.__version__, cv2.__version__, transformers.__version__)" >> "%L%" 2>&1
python "%SRC%\build_tracks.py" --ds both >> "%L%" 2>&1
echo EXIT %ERRORLEVEL% >> "%L%"
echo Done. Log: %L%
timeout /t 10
