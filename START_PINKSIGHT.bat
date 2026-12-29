@echo off
setlocal
title PinkSight - keep this window open
cd /d "%~dp0"
set "PY=%~dp0windows_tools\python\tools\python.exe"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PIP_CACHE_DIR=%~dp0windows_tools\downloads"

if exist "%PY%" goto parts
echo.
echo The first start needs the internet and takes a few minutes. After that, PinkSight works offline.
echo Everything goes into the folder "windows_tools" here. Nothing is installed on this computer.
echo.
echo 1 of 2. Fetching Python...
if not exist "windows_tools\python" mkdir "windows_tools\python"
curl.exe -L --fail --retry 3 -o "windows_tools\python.zip" "https://www.nuget.org/api/v2/package/python/3.12.10"
if errorlevel 1 goto failed
tar.exe -xf "windows_tools\python.zip" -C "windows_tools\python"
if errorlevel 1 goto failed
del "windows_tools\python.zip"
if not exist "%PY%" goto failed

:parts
"%PY%" -c "import sys; sys.exit(open('requirements.txt').read() != open(r'windows_tools\ready.txt').read())" >nul 2>nul
if not errorlevel 1 goto start
echo.
echo 2 of 2. Fetching the parts PinkSight needs...
"%PY%" -m pip --version >nul 2>nul
if errorlevel 1 "%PY%" -m ensurepip >nul
"%PY%" -m pip install --disable-pip-version-check --no-warn-script-location --retries 10 -r requirements.txt msvc-runtime
if errorlevel 1 goto failed
copy /y requirements.txt "windows_tools\ready.txt" >nul
if exist "windows_tools\downloads" rmdir /s /q "windows_tools\downloads"

:start
echo.
echo PinkSight is starting. It opens in your web browser.
echo Keep this window open while you use it. To stop PinkSight, close this window.
echo.
"%PY%" -m streamlit run app.py --server.address localhost --server.headless false --server.showEmailPrompt false
echo.
echo PinkSight has stopped.
pause
exit /b 0

:failed
echo.
echo It did not finish. Check the internet connection, then double-click START_PINKSIGHT.bat again.
echo If it keeps failing, take a photo of this window.
echo.
pause
exit /b 1
