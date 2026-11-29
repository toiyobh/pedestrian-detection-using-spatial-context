@echo off
REM Step 3: download the 53 PIE videos (~75 GB) into ped_data\videos\PIE_clips\setXX\  (resumable: re-run to continue)
call "%~dp0_env.bat"
setlocal enabledelayedexpansion
set L=%LOGS%\03_download_pie.txt
set V=%PED_DATA%\videos\PIE_clips
echo ==== start %DATE% %TIME% ==== >> "%L%"
for /f "tokens=1,2" %%a in (%~dp0pie_videos.txt) do (
  if not exist "%V%\%%a" mkdir "%V%\%%a"
  echo %%a/%%b !TIME! >> "%L%"
  curl.exe -sS -L --retry 5 --retry-delay 10 -C - -o "%V%\%%a\%%b.mp4" https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/%%a/%%b.mp4 >> "%L%" 2>&1
)
python "%SRC%\verify_videos.py" --ds pie >> "%L%" 2>&1
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
