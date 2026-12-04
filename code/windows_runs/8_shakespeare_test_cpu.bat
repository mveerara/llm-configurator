@echo off
REM THE SHAKESPEARE TEST (29 Nov 2026): Shakespeare parent + Thirukkural parent -> does the child read out
REM kural meanings in Shakespearean English? Setup unchanged; two parent families + the Wikipedia child as control.
REM
REM Order (each step is skipped if already done, so it is safe to stop and run again):
REM   1. build the Shakespeare parent, seed 1234                       (about 4-6 h)
REM   2. family A child, repeat 1  (Shakespeare 1234 + Tamil 1234)      (about 3-4 h)
REM   3. control: Wikipedia child, repeat 1, same upbringing            (about 3-4 h)
REM   4. FIRST VERDICT  -> shakespeare_report.txt  (after about 12 h)
REM   5. build the Tamil parent, seed 4321                              (about 4-6 h)
REM   6. build the Shakespeare parent, seed 4321                        (about 4-6 h)
REM   7. family B child, repeats 1 and 2                                (about 7 h)
REM   8. family A child, repeat 2                                       (about 3-4 h)
REM   9. FINAL VERDICT -> shakespeare_report.txt + blind sheet           (total about 35-45 h)
REM 30 Nov: parents are always built with AdamW, as the originals (no fallback); save points go to D:.
REM Before starting: restart Windows, keep plugged in, no sleep, at least 6 GB free on C:.
set BAND=0.10
set NOISE_SIGMA=0.005
set SEED_B=4321
REM ------------------------------------------------------------------
cd /d "%~dp0"
set PY=%~dp0..\venv\Scripts\python.exe
set PYTHONUTF8=1
set FD=%~dp0from_drive
set SAVE=D:\Independent Research\LLM Configurator run\savepoints
set LOG=shakespeare_log.txt
set COMMON=--layers_dir "%FD%" --bands %BAND% --noise_sigma %NOISE_SIGMA% --models_list child_avg --snapshot_bridge 0
echo Running... progress goes to %LOG% (Claude can read it).

echo === [1] Shakespeare parent seed 1234 >> %LOG%
"%PY%" -u build_parent_any.py --kind shk --seed 1234 --out "%FD%" >> %LOG% 2>&1

echo === [2] family A repeat 1 >> %LOG%
"%PY%" -u shakespeare_child.py %COMMON% --run_name shk_A --en_name shk --ta_name ta --en_eval "%FD%\shk_eval.pt" --repeats 1 >> %LOG% 2>&1
echo === [3] control: Wikipedia child repeat 1 >> %LOG%
"%PY%" -u shakespeare_child.py %COMMON% --run_name shk_W --en_name en --ta_name ta --repeats 1 >> %LOG% 2>&1
echo === [4] first verdict >> %LOG%
"%PY%" -u shakespeare_report.py >> %LOG% 2>&1

echo === [5] Tamil parent seed %SEED_B% >> %LOG%
"%PY%" -u build_parent_any.py --kind ta --seed %SEED_B% --out "%FD%" --save_dir "%SAVE%" >> %LOG% 2>&1
echo === [6] Shakespeare parent seed %SEED_B% >> %LOG%
"%PY%" -u build_parent_any.py --kind shk --seed %SEED_B% --out "%FD%" --save_dir "%SAVE%" >> %LOG% 2>&1

echo === [7] family B repeats 1-2 >> %LOG%
"%PY%" -u shakespeare_child.py %COMMON% --run_name shk_B --en_name shk_s%SEED_B% --ta_name ta_s%SEED_B% --en_eval "%FD%\shk_eval.pt" --repeats 2 >> %LOG% 2>&1
echo === [8] family A repeat 2 >> %LOG%
"%PY%" -u shakespeare_child.py %COMMON% --run_name shk_A --en_name shk --ta_name ta --en_eval "%FD%\shk_eval.pt" --repeats 2 >> %LOG% 2>&1
echo === [9] final verdict >> %LOG%
"%PY%" -u shakespeare_report.py >> %LOG% 2>&1
echo [exit code %ERRORLEVEL%] >> %LOG%
echo Finished. Tell Claude.
pause
