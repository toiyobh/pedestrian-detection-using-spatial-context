@echo off
REM Train/evaluate baseline vs spatial models on PIE (resumable). Then write results\results_spatial.md
call "%~dp0_env.bat"
set L=%LOGS%\08_train_pie.txt
echo ==== start %DATE% %TIME% ==== >> "%L%"
call "%~dp0_gpu_log_start.bat" train_pie
python "%SRC%\train.py" --ds pie >> "%L%" 2>&1
call "%~dp0_gpu_log_stop.bat"
python "%SRC%\report.py" >> "%L%" 2>&1
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
