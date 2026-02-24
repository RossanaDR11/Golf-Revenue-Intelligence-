@echo off
echo Starting Golf Revenue Intelligence App...
cd /d "%~dp0"
streamlit run app.py --server.port 8504
pause
