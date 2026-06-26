@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
title Law Agent
cd /d "%~dp0"

set "PYTHON=D:\anaconda\envs\base_python\python.exe"
set "STREAMLIT=D:\anaconda\envs\base_python\Scripts\streamlit.exe"
set "PORT=8501"

set "KMP_DUPLICATE_LIB_OK=TRUE"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"

echo.
echo   ========================================
echo     Law Agent v0.3
echo     Python 3.12 ^| LangGraph ^| ChromaDB
echo   ========================================
echo.

:: ---- 1. Check Python env ----
if not exist "%PYTHON%" (
    echo [ERROR] Python not found: %PYTHON%
    pause
    exit /b 1
)
echo [OK] Python: base_python

:: ---- 2. Check Streamlit ----
if not exist "%STREAMLIT%" (
    echo [ERROR] Streamlit not installed
    echo Run: %PYTHON% -m pip install streamlit
    pause
    exit /b 1
)
echo [OK] Streamlit ready

:: ---- 3. Kill old process on port ----
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%PORT% " ^| findstr "LISTENING" 2^>nul') do (
    echo [INFO] Killing old process PID=%%a
    taskkill /F /PID %%a >nul 2>&1
)
echo [OK] Port %PORT% free

:: ---- 4. Clean cache ----
for /f "delims=" %%d in ('dir /s /b /ad __pycache__ 2^>nul') do (
    rd /s /q "%%d" >nul 2>&1
)
del /s /q *.pyc >nul 2>&1
echo [OK] Cache cleaned

:: ---- 5. Check knowledge base ----
set "KB_OK=0"
if exist "data\kb_manifest.json" set "KB_OK=1"
if exist "data\chroma_db"          set "KB_OK=1"

if "%KB_OK%"=="0" (
    echo.
    echo [INFO] Knowledge base not initialized. Ingesting...
    echo ----------------------------------------
    "%PYTHON%" scripts\ingest.py --full
    if errorlevel 1 (
        echo [ERROR] Ingestion failed
        pause
        exit /b 1
    )
    echo [OK] Ingestion done
) else (
    echo [OK] Knowledge base ready
)

:: ---- 6. Launch ----
echo.
echo   ========================================
echo   Starting at http://localhost:%PORT%
echo   Press Ctrl+C to stop
echo   ========================================
echo.

start "LawAgent" http://localhost:%PORT%
"%STREAMLIT%" run app.py --server.port %PORT% --server.headless true

pause
