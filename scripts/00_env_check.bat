@echo off
REM Environment check (read-only, ~10 s). Writes ped_data\logs\env_check.txt
set PD=%USERPROFILE%\ped_data
if not exist "%PD%\logs" mkdir "%PD%\logs"
set LOG=%PD%\logs\env_check.txt
echo ==== %DATE% %TIME% ==== > "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv >> "%LOG%" 2>&1
echo ---- conda locations ---- >> "%LOG%"
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3") do if exist "%%~P\Scripts\activate.bat" echo FOUND %%~P >> "%LOG%"
where python >> "%LOG%" 2>&1
where conda >> "%LOG%" 2>&1
where ffmpeg >> "%LOG%" 2>&1
where curl >> "%LOG%" 2>&1
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do if exist "%%~P\Scripts\activate.bat" (
  call "%%~P\Scripts\activate.bat" "%%~P"
  call conda env list >> "%LOG%" 2>&1
  goto :gotconda
)
:gotconda
python -c "import sys;print(sys.version)" >> "%LOG%" 2>&1
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> "%LOG%" 2>&1
python -c "import cv2;print('cv2',cv2.__version__)" >> "%LOG%" 2>&1
python -c "import transformers;print('transformers',transformers.__version__)" >> "%LOG%" 2>&1
wmic cpu get name,NumberOfCores >> "%LOG%" 2>&1
wmic OS get TotalVisibleMemorySize >> "%LOG%" 2>&1
wmic logicaldisk get caption,freespace,size >> "%LOG%" 2>&1
echo DONE >> "%LOG%"
echo Env check finished. You can close this window.
timeout /t 5
