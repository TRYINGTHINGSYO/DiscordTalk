@echo off
setlocal
cd /d "%~dp0"

set "DISCORDTALK_PYTHON=%~dp0.venv-tts\Scripts\python.exe"
if exist "%DISCORDTALK_PYTHON%" goto run_config

set "DISCORDTALK_PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "%DISCORDTALK_PYTHON%" goto run_config

where py >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0scripts\configure_assistant.py"
    goto config_done
)

where python >nul 2>nul
if not errorlevel 1 (
    python "%~dp0scripts\configure_assistant.py"
    goto config_done
)

echo Python 3 was not found.
echo Install Python 3.11 or 3.12, then run this configuration tool again.
set "DISCORDTALK_EXIT_CODE=1"
goto finish

:run_config
"%DISCORDTALK_PYTHON%" "%~dp0scripts\configure_assistant.py"

:config_done
set "DISCORDTALK_EXIT_CODE=%ERRORLEVEL%"

:finish
echo.
pause
exit /b %DISCORDTALK_EXIT_CODE%
