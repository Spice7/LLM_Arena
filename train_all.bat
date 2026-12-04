@echo off
rem LLM Arena - train 4 LoRA adapters sequentially (logical, aggressive, cautious, social)
rem Double-click this file. Progress: logs\train\*.log, logs\train\progress.json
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
  echo [ERROR] .venv not found. Create it first ^(see docs\LOCAL_SETUP.md^).
  pause
  exit /b 1
)
if not exist "data\synth\logical\train.jsonl" llm-arena make-data
echo [1/2] Smoke test (1 step, save, eval, generation) ...
llm-arena train --config configs\train.json --smoke
if errorlevel 1 (
  echo [ERROR] Smoke test failed. See logs\train\smoke\
  pause
  exit /b 1
)
echo [2/2] Full training ...
llm-arena train --config configs\train.json %*
echo.
echo Training script finished. Logs: logs\train\
pause
