@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing Python environment. Follow README.md first.
  pause
  exit /b 1
)
if not exist "dist\index.html" (
  echo Missing frontend build. Run npm.cmd run build first.
  pause
  exit /b 1
)
start "" "http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
pause
