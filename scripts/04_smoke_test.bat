@echo off
REM Step 4 (~5 min): GPU smoke test. Spatial extraction on the first 600 frames of 2 JAAD (and 1 PIE, if downloaded)
REM videos with QA overlays, then a 2-epoch training run of every model. Outputs go to *_smoke folders/files only.
call "%~dp0_env.bat"
set L=%LOGS%\04_smoke_test.txt
echo ==== start %DATE% %TIME% ==== > "%L%"
call "%~dp0_gpu_log_start.bat" smoke
python "%SRC%\extract_scene.py" --ds jaad --max_videos 2 --max_frames 600 --vis 12 --tag smoke2 >> "%L%" 2>&1
if exist "%PED_DATA%\videos\PIE_clips\set05\video_0001.mp4" python "%SRC%\extract_scene.py" --ds pie --videos set05/video_0001 --vis 8 --tag smoke2 >> "%L%" 2>&1
python "%SRC%\train.py" --ds jaad --smoke --scene_tag smoke2 >> "%L%" 2>&1
call "%~dp0_gpu_log_stop.bat"
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
