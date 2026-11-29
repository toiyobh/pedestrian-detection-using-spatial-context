@echo off
REM Step 2: download JAAD clips (3.1 GB) from the York University server and unzip into ped_data\videos\JAAD_clips
call "%~dp0_env.bat"
set L=%LOGS%\02_download_jaad.txt
set V=%PED_DATA%\videos
if not exist "%V%" mkdir "%V%"
echo ==== start %DATE% %TIME% ==== > "%L%"
curl.exe -L --retry 5 --retry-delay 10 -C - -o "%V%\JAAD_clips.zip" http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip >> "%L%" 2>&1
echo curl exit %ERRORLEVEL% >> "%L%"
tar -xf "%V%\JAAD_clips.zip" -C "%V%" >> "%L%" 2>&1
echo tar exit %ERRORLEVEL% >> "%L%"
dir /b "%V%\JAAD_clips" | find /c ".mp4" >> "%L%"
python "%SRC%\verify_videos.py" --ds jaad >> "%L%" 2>&1
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
