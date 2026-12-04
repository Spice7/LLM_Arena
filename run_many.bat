@echo off
rem LLM Arena - many 5-match rotation sets with different seeds (trained A-D + base E)
rem Re-running continues where it stopped (finished sets are skipped).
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
llm-arena rotation-many --llm-config configs\llm.trained.json --prefix batch1 --start-seed 2 --count 16 --max-hours 5.2 --include logs\s-20261203-144443 %*
echo.
echo Batch finished. Results: logs\batch1\aggregate.txt
pause
