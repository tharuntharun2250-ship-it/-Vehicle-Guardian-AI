@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Existing environment not found. Run start-windows.bat first.
 pause
 exit /b 1
)
echo Open http://127.0.0.1:8002 in your browser
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8002
pause
