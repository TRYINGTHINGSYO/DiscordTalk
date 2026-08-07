@echo off
setlocal
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-discordtalk.ps1" %*
set "DISCORDTALK_EXIT_CODE=%ERRORLEVEL%"

if not "%DISCORDTALK_EXIT_CODE%"=="0" (
    echo.
    echo DiscordTalk did not start successfully. Review the message above.
    pause
)

exit /b %DISCORDTALK_EXIT_CODE%
