@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto fail
)
echo Installing CPU inference dependencies, first run may take several minutes...
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Open http://127.0.0.1:8002 in your browser
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8002
goto end
:fail
echo Setup failed. Check Python and internet access.
:end
pause
