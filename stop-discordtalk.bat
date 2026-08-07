@echo off
setlocal
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-discordtalk.ps1" %*
set "DISCORDTALK_EXIT_CODE=%ERRORLEVEL%"

echo.
pause
exit /b %DISCORDTALK_EXIT_CODE%
