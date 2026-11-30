@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Zeink.ps1" %*
set "ZEINK_EXIT=%ERRORLEVEL%"
endlocal & set "ZEINK_EXIT=%ZEINK_EXIT%"
if not "%ZEINK_EXIT%"=="0" (
    echo.
    echo Zeink failed with exit code %ZEINK_EXIT%.
    pause
)
exit /b %ZEINK_EXIT%
