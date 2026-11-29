@echo off
REM Download the two pretrained models (~110 MB + ~100 MB) from huggingface.co with curl into ped_data\models
call "%~dp0_env.bat"
set L=%LOGS%\00_get_models.txt
set M=%PED_DATA%\models
set S=%M%\segformer-b2-cityscapes
set D=%M%\da2-metric-outdoor-small
if not exist "%S%" mkdir "%S%"
if not exist "%D%" mkdir "%D%"
echo ==== start %DATE% %TIME% ==== > "%L%"
for %%f in (config.json preprocessor_config.json pytorch_model.bin) do curl.exe -sS -L --retry 5 -o "%S%\%%f" https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/resolve/main/%%f >> "%L%" 2>&1
for %%f in (config.json preprocessor_config.json model.safetensors) do curl.exe -sS -L --retry 5 -o "%D%\%%f" https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/resolve/main/%%f >> "%L%" 2>&1
dir "%S%" "%D%" >> "%L%"
echo ==== end %DATE% %TIME% ==== >> "%L%"
echo Done. Log: %L%
timeout /t 10
