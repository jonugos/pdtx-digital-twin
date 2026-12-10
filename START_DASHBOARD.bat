@echo off
setlocal enabledelayedexpansion
title CarePath Adaptive Twin - Dashboard

echo.
echo ========================================
echo   CarePath Adaptive Twin Dashboard Launcher
echo ========================================
echo.

set "ROOT=%~dp0"
set "FRONTEND_DIR=%ROOT%frontend"
set "BACKEND_DIR=%ROOT%backend"
set "PORT=3000"
set "HOST=localhost"
set "BIND_HOST=0.0.0.0"
set "URL=http://%HOST%:%PORT%/"
set "ALT_URL=http://127.0.0.1:%PORT%/"
set "BACKEND_PORT=8010"
set "BACKEND_HEALTH_URL=http://localhost:%BACKEND_PORT%/health"
set "API_SELECTOR=%ROOT%scripts\runtime\select_api_root.py"
set "OUT_LOG=%ROOT%frontend-dev.out.log"
set "ERR_LOG=%ROOT%frontend-dev.err.log"
set "BACKEND_OUT_LOG=%ROOT%backend-dev.out.log"
set "BACKEND_ERR_LOG=%ROOT%backend-dev.err.log"

if not exist "%FRONTEND_DIR%" (
    echo ERROR: Frontend directory not found: "%FRONTEND_DIR%"
    pause
    exit /b 1
)

where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: npm.cmd was not found in PATH.
    echo Please install Node.js and npm, then run this script again.
    pause
    exit /b 1
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo Installing frontend dependencies...
    pushd "%FRONTEND_DIR%" >nul
    npm.cmd install
    if errorlevel 1 (
        popd >nul
        echo.
        echo ERROR: npm install failed. Check the output above.
        pause
        exit /b 1
    )
    popd >nul
)

echo Dashboard URL: %URL%
echo.

call :ENSURE_BACKEND
call :RESOLVE_API_BASE

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 '%URL%' | Out-Null; exit 0 } catch { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 '%ALT_URL%' | Out-Null; exit 0 } catch { exit 1 } }"
if not errorlevel 1 (
    echo Dashboard is already running.
    start "" "%URL%"
    exit /b 0
)

set "PORT_PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr LISTENING ^| findstr /R /C:":%PORT% "') do (
    set "PORT_PID=%%P"
    goto :PORT_CHECK
)
goto :START_SERVER

:PORT_CHECK
echo Port %PORT% is in use by PID %PORT_PID%.
echo Attempting to stop stale process...
taskkill /PID %PORT_PID% /F >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: Could not free port %PORT% (PID %PORT_PID%).
    echo Stop that process manually, then run this launcher again.
    pause
    exit /b 1
)
timeout /t 1 >nul
echo Port %PORT% released.

:START_SERVER
echo Starting Vite in background...
if defined RESOLVED_API_BASE (
    set "DEV_COMMAND=set VITE_API_BASE_URL=%RESOLVED_API_BASE%&& cd /d ""%FRONTEND_DIR%"" && npm.cmd run dev -- --host %BIND_HOST% --port %PORT% --strictPort 1>""%OUT_LOG%"" 2>""%ERR_LOG%"""
) else (
    set "DEV_COMMAND=cd /d ""%FRONTEND_DIR%"" && npm.cmd run dev -- --host %BIND_HOST% --port %PORT% --strictPort 1>""%OUT_LOG%"" 2>""%ERR_LOG%"""
)
start "CarePath Frontend Dev Server" /MIN cmd /c "%DEV_COMMAND%"

for /l %%I in (1,1,60) do (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 '%URL%' | Out-Null; exit 0 } catch { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 '%ALT_URL%' | Out-Null; exit 0 } catch { exit 1 } }"
    if not errorlevel 1 goto :READY
    timeout /t 1 >nul
)

echo.
echo ERROR: Frontend did not become ready at %URL% within 60 seconds.
if exist "%ERR_LOG%" (
    echo.
    echo Last frontend error output:
    type "%ERR_LOG%"
)
pause
exit /b 1

:READY
echo Dashboard is running at %URL%
start "" "%URL%"
echo.
echo Frontend stays running in background.
echo You can close this launcher window safely.
exit /b 0

:RESOLVE_API_BASE
set "RESOLVED_API_BASE="
if not exist "%API_SELECTOR%" (
    exit /b 0
)

for /f "usebackq delims=" %%U in (`python "%API_SELECTOR%" --print-api-base 2^>nul`) do (
    set "RESOLVED_API_BASE=%%U"
    goto :RESOLVE_API_BASE_DONE
)

:RESOLVE_API_BASE_DONE
if defined RESOLVED_API_BASE (
    echo Frontend API target pinned to %RESOLVED_API_BASE%
) else (
    echo WARNING: Could not resolve best API root automatically. Frontend will use built-in fallback behavior.
)
exit /b 0

:ENSURE_BACKEND
if not exist "%BACKEND_DIR%" (
    echo Backend directory not found. Launching UI preview only; simulation and recommendation will be unavailable.
    exit /b 0
)

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 '%BACKEND_HEALTH_URL%' | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
    echo Backend API is already running.
    exit /b 0
)

set "BACKEND_PORT_PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr LISTENING ^| findstr /R /C:":%BACKEND_PORT% "') do (
    set "BACKEND_PORT_PID=%%P"
    goto :BACKEND_PORT_CHECK
)
goto :BACKEND_START

:BACKEND_PORT_CHECK
echo Backend port %BACKEND_PORT% is already in use by PID %BACKEND_PORT_PID%.
echo Skipping backend auto-start to avoid duplicate server instances.
exit /b 0

:BACKEND_START

where python >nul 2>&1
if errorlevel 1 (
    echo Python not found in PATH. Launching UI preview only; simulation and recommendation will be unavailable.
    exit /b 0
)

set "BACKEND_PY=python"
if exist "%BACKEND_DIR%\venv\Scripts\python.exe" (
    set "BACKEND_PY=%BACKEND_DIR%\venv\Scripts\python.exe"
)

echo Starting backend API in background...
start "CarePath Backend API" /MIN cmd /c "cd /d ""%BACKEND_DIR%"" && ""%BACKEND_PY%"" -m uvicorn main:app --host 0.0.0.0 --port %BACKEND_PORT% 1>""%BACKEND_OUT_LOG%"" 2>""%BACKEND_ERR_LOG%"""

for /l %%I in (1,1,30) do (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 '%BACKEND_HEALTH_URL%' | Out-Null; exit 0 } catch { exit 1 }"
    if not errorlevel 1 (
        echo Backend API is running at http://localhost:%BACKEND_PORT%
        exit /b 0
    )
    timeout /t 1 >nul
)

echo WARNING: Backend did not become ready in 30 seconds.
echo The dashboard will still start in UI preview mode.
if exist "%BACKEND_ERR_LOG%" (
    echo Last backend error output:
    type "%BACKEND_ERR_LOG%"
)
exit /b 0
