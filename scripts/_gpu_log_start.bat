REM usage: call _gpu_log_start.bat NAME   -> samples GPU power/util every 2 s into logs\gpu_NAME.csv
start "gpulog" /b cmd /c nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu --format=csv -l 2 ^> "%LOGS%\gpu_%1.csv"
