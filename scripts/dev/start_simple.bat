@echo off
echo Starting AI Signature Verification System...
echo.

REM Start API in background
start /min python api_server.py --host 127.0.0.1 --port 8000

REM Wait 3 seconds
timeout /t 3 /nobreak >nul

REM Start Streamlit
python -m streamlit run streamlit_app.py --server.port 8502 --server.address 127.0.0.1
