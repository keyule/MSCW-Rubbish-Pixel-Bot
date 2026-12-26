@echo off
cd /d "%~dp0"
call tools\find_python.bat || (pause & exit /b 1)
%PY% app.py -u
if errorlevel 1 pause
