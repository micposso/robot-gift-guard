@echo off
cd /d "%~dp0"
if exist "assets\voice-alert.mp3" (echo Using recorded voice) else (echo Using alert chime)
".venv\Scripts\python.exe" watch.py live --pan 14 --low-light --window 30 --threshold 0.34
if errorlevel 1 pause
