@echo off
REM Replication of the band result on the laptop CPU: fresh noise seeds + per-item paired test.
REM TUNABLE SETTINGS - change these lines:
set BANDS=0.10
set REPEATS=2
set NOISE_SIGMA=0.005
set MODELS=child_avg,base
REM ------------------------------------------------------------------
REM About 10-12 hours with the settings above (4 runs). Restart Windows first; keep plugged in, no sleep.
REM Safe to stop and run again: finished runs are kept and skipped. Results: upbringing_rep_results.json / upbringing_rep_report.txt
cd /d "%~dp0"
set PY=%~dp0..\venv\Scripts\python.exe
set PYTHONUTF8=1
echo Running... progress goes to upbringing_rep_log.txt (Claude can read it).
"%PY%" -u upbringing_rep.py --layers_dir "%~dp0from_drive" --bands %BANDS% --repeats %REPEATS% --noise_sigma %NOISE_SIGMA% --models_list %MODELS% --snapshot_bridge 0 >> upbringing_rep_log.txt 2>&1
echo [exit code %ERRORLEVEL%] >> upbringing_rep_log.txt
echo Finished. Tell Claude.
pause
