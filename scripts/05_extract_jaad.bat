@echo off
REM Spatial-context extraction for JAAD (every 5th frame). Resumable: re-run skips finished videos.
call "%~dp0_env.bat"
set L=%LOGS%\05_extract_jaad.txt
echo ==== start %DATE% %TIME% ==== >> "%L%"
call "%~dp0_gpu_log_start.bat" extract_jaad
python "%SRC%\extract_scene.py" --ds jaad --vis 30 >> "%L%" 2>&1
call "%~dp0_gpu_log_stop.bat"
python "%SRC%\features.py" --ds jaad >> "%L%" 2>&1
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
