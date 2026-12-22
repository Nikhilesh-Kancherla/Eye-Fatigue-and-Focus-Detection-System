@echo off
title FocusAI - Learning Platform & Classroom Portal
echo.
echo ============================================================
echo   FocusAI - AI-Powered Learning Platform
echo   Web Server Starting on http://localhost:8000 ...
echo ============================================================
echo.

:: Navigate to project directory
cd /d "%~dp0"

:: Start Ollama if not already running
echo Checking Ollama server...
tasklist /fi "imagename eq ollama.exe" 2>NUL | find /i "ollama.exe" >NUL
if "%ERRORLEVEL%"=="1" (
    where ollama >NUL 2>&1
    if "%ERRORLEVEL%"=="0" (
        echo Starting Ollama background server from PATH...
        start "" /b ollama serve
        timeout /t 3 /nobreak >NUL
    ) else if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
        echo Starting Ollama background server...
        start "" /b "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
        timeout /t 3 /nobreak >NUL
    ) else (
        echo [INFO] Ollama executable not found. Vision monitoring, quizzes, flashcards, and summaries work offline; install Ollama and pull qwen3:4b for full LLM chat.
    )
)

:: Run Uvicorn
echo Starting FastAPI application with Uvicorn...
echo Open in browser: http://localhost:8000
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

pause
