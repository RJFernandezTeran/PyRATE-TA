@echo off
rem PyRATE-TA launcher.
rem Starts the GUI from the repository's virtual environment without a console window.
rem Any arguments (e.g. a data file to open) are passed on to the application.
rem Fallbacks, in order: repo .venv, "uv run", an installed pyrate-ta-app on PATH.

setlocal
set "REPO=%~dp0.."

if exist "%REPO%\.venv\Scripts\pythonw.exe" (
    start "" "%REPO%\.venv\Scripts\pythonw.exe" -m pyrate_ta.launcher %*
    exit /b 0
)

where uv >nul 2>nul
if %errorlevel%==0 (
    pushd "%REPO%"
    start "" uv run --project "%REPO%" pythonw -m pyrate_ta.launcher %*
    popd
    exit /b 0
)

where pyrate-ta-app >nul 2>nul
if %errorlevel%==0 (
    start "" pyrate-ta-app %*
    exit /b 0
)

echo PyRATE-TA could not be started.
echo No virtual environment found at "%REPO%\.venv", and neither "uv" nor "pyrate-ta-app" is on PATH.
echo Create the environment first, e.g.:  uv sync   (run in "%REPO%")
pause
exit /b 1
