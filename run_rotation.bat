@echo off
rem LLM Arena - 5-match role rotation set with trained adapters (A-D) + base model (E)
rem Usage: double-click. Optional args are passed to "llm-arena rotation".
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
llm-arena rotation --llm-config configs\llm.trained.json --seed 1 %*
echo.
echo Rotation set finished. Logs: logs\
pause
