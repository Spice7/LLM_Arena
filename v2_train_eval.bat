@echo off
rem LLM Arena v2 - synthetic data v2 -> continue training 4 adapters -> 3 evaluation sets (15 matches)
rem Double-click this file. Keeps v1 adapters (adapters\trained) untouched.
rem Progress: logs\train_v2\*.log, logs\v2eval\progress.json
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if exist "%~dp0..\.venv\Scripts\activate.bat" (
  call "%~dp0..\.venv\Scripts\activate.bat"
) else if exist "%~dp0.venv\Scripts\activate.bat" (
  call "%~dp0.venv\Scripts\activate.bat"
) else (
  echo [ERROR] .venv not found.
  pause
  exit /b 1
)
if not exist "data\synth_v2\logical\train.jsonl" (
  echo [0/3] Building synthetic data v2 ^(+ filtered real speeches from logs\batch1^) ...
  llm-arena make-data --out data\synth_v2 --per-style 300 --real-logs logs\batch1 --real-per-style 20
  if errorlevel 1 (
    echo [ERROR] make-data failed.
    pause
    exit /b 1
  )
)
echo [1/3] Smoke test (continue from v1 adapter, 1 step) ...
llm-arena train --config configs\train_v2.json --smoke
if errorlevel 1 (
  echo [ERROR] Smoke test failed. See logs\train_v2\smoke\
  pause
  exit /b 1
)
echo [2/3] Continue training ...
llm-arena train --config configs\train_v2.json
if errorlevel 1 (
  echo [WARN] Training reported a problem. Check logs\train_v2\ - evaluation is skipped.
  pause
  exit /b 1
)
echo [3/3] Evaluation: 3 rotation sets with the same seeds as batch1 (2-4) ...
llm-arena rotation-many --llm-config configs\llm.trained_v2.json --prefix v2eval --start-seed 2 --count 3 --max-hours 2
echo.
echo Done. Results: logs\v2eval\aggregate.txt
pause
