@echo off
REM shared environment for all steps
set PED_DATA=%USERPROFILE%\ped_data
set SRC=%~dp0..\src
set LOGS=%PED_DATA%\logs
set HF_HOME=%PED_DATA%\hf_cache
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
if not exist "%LOGS%" mkdir "%LOGS%"
call "%LOCALAPPDATA%\anaconda3\Scripts\activate.bat" "%LOCALAPPDATA%\anaconda3"
