@echo off
REM Train/evaluate baseline vs spatial models on JAAD (resumable). Then write results\results_spatial.md
call "%~dp0_env.bat"
set L=%LOGS%\07_train_jaad.txt
echo ==== start %DATE% %TIME% ==== >> "%L%"
call "%~dp0_gpu_log_start.bat" train_jaad
python "%SRC%\train.py" --ds jaad >> "%L%" 2>&1
call "%~dp0_gpu_log_stop.bat"
python "%SRC%\report.py" >> "%L%" 2>&1
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
