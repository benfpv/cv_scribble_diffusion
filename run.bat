@echo off
rem Starts the app, or one of the commands that "run.bat help" lists.
setlocal
cd /d "%~dp0"

rem Python's own launcher would otherwise download a version that is not installed.
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "CHECK=import sys; sys.exit(not (3, 11) <= sys.version_info < (3, 15))"
set "PYTHON="
for %%V in (3.14 3.13 3.12 3.11) do if not defined PYTHON py -%%V -c "%CHECK%" >nul 2>nul && set "PYTHON=py -%%V"
for %%P in (python3 python .venv\Scripts\python.exe) do if not defined PYTHON %%P -c "%CHECK%" >nul 2>nul && set "PYTHON=%%P"
if not defined PYTHON (
    echo   [FAIL] No Python 3.11, 3.12, 3.13 or 3.14 was found.
    echo          Install one from https://www.python.org/downloads/, then run this again.
    set "RESULT=1"
    goto :end
)

%PYTHON% tools\bootstrap.py %*
set "RESULT=%errorlevel%"

:end
rem Started with a double click, the window would close before anyone can read the error.
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%
