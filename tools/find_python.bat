@echo off
rem Sets PY to a Python the bot's packages work with (setup.bat and start.bat call this).
rem Text reading (onnxruntime) has nothing for Python 3.15 yet.
set "PY="
python -c "import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 14))" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY exit /b 0
for %%v in (3.14 3.13 3.12) do if not defined PY (
    py -%%v -c "pass" >nul 2>nul && set "PY=py -%%v"
)
if defined PY exit /b 0
echo The bot needs Python 3.14, and it isn't installed. Python 3.15 is too new for it.
echo Get it from https://www.python.org/downloads/release/python-3146/ - see README step 1.
exit /b 1
