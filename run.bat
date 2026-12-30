@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found.
  echo Create it with: py -3.12 -m venv .venv
  echo Then run: .venv\Scripts\activate ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
endlocal
