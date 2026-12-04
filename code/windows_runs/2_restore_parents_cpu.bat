@echo off
REM Rebuilds the two parents from the 3 files in "from_drive" (uses your existing CPU Python in LLMConfig\venv).
cd /d "%~dp0"
set PY=%~dp0..\venv\Scripts\python.exe
"%PY%" persist_parents.py --restore --drive_dir "%~dp0from_drive" --models "%~dp0models" > restore_log.txt 2>&1
type restore_log.txt
echo Done. Tell Claude.
pause
