@echo off
title Gastro-AI API Server
echo.
echo ==========================================
echo   Starting Gastro-AI API Server...
echo ==========================================
echo.

if "%GROQ_API_KEY%"=="" (
    echo [!] WARNING: GROQ_API_KEY environment variable is not set.
    echo     The API might not be able to generate responses.
    echo     Please set it using: set GROQ_API_KEY=your_key
    echo.
)

echo [*] Starting FastAPI server on http://127.0.0.1:8000
echo [*] Open index.html in your browser to use Gastro-AI
echo.
uvicorn api:app --reload --host 127.0.0.1 --port 8000
pause
