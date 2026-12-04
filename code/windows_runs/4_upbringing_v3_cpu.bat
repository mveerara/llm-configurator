@echo off
REM Upbringing v3 on the laptop CPU. TUNABLE SETTINGS - change these lines:
set BANDS=0.02,0.05,0.10
set NOISE_SIGMA=0.005
set MODELS=child_avg,base
REM ------------------------------------------------------------------
REM Several hours on CPU. Keep the laptop plugged in and set to never sleep.
REM Safe to stop (close the window) and run again later: finished runs are kept and skipped.
cd /d "%~dp0"
set PY=%~dp0..\venv\Scripts\python.exe
set PYTHONUTF8=1
echo Running... progress goes to upbringing_v3_log.txt (Claude can read it).
"%PY%" -u upbringing_v3_any.py --layers_dir "%~dp0from_drive" --bands %BANDS% --noise_sigma %NOISE_SIGMA% --models_list %MODELS% --snapshot_bridge 0 >> upbringing_v3_log.txt 2>&1
echo [exit code %ERRORLEVEL%] >> upbringing_v3_log.txt
echo Finished. Tell Claude.
pause
