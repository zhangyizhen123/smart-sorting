@echo off
setlocal
rem Live demo: MaixCAM 2 keeps taking photos, this computer recognises the blocks in the newest one.
rem Connect the camera by USB first. Page: http://127.0.0.1:8780/  Stop: Ctrl+C or close this window.
rem To replay saved photos instead of the camera, add: --folder PATH
set "SORTING_DEMO_PYTHON=%~dp0.venv-vision\Scripts\python.exe"
if not exist "%SORTING_DEMO_PYTHON%" (
  echo The vision Python environment is missing. See docs\Agent handover notes for setup.
  pause
  exit /b 1
)
echo Loading the model, the page opens in a few seconds...
"%SORTING_DEMO_PYTHON%" "%~dp0vision\scripts\live_demo.py" --open %*
if errorlevel 1 (
  echo Live demo stopped with an error.
  pause
  exit /b 1
)
endlocal
