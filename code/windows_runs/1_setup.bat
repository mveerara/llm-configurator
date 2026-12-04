@echo off
REM One-time setup: PyTorch for Intel GPU (xpu). Everything is logged to setup_log.txt for Claude to read.
cd /d "%~dp0"
echo Setting up... this takes 10-15 minutes. Output goes to setup_log.txt
if not exist env\Scripts\python.exe python -m venv env
set PY=env\Scripts\python.exe
(
 echo === python
 %PY% --version
 echo === pip upgrade
 %PY% -m pip install --upgrade pip
 echo === torch xpu
 %PY% -m pip install torch --index-url https://download.pytorch.org/whl/xpu
 echo === other libraries
 %PY% -m pip install transformers datasets safetensors numpy
 echo === check
 %PY% -c "import torch; print('torch', torch.__version__); print('Intel GPU found:', torch.xpu.is_available()); print(torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'NO GPU')"
) > setup_log.txt 2>&1
type setup_log.txt | findstr /C:"Intel GPU found" /C:"torch " /C:"ERROR" /C:"error"
echo Done. Tell Claude.
pause
