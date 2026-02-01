@echo off
cd /d "%~dp0"
echo Installing dependencies if needed...
pip install -q streamlit pandas numpy plotly 2>nul
echo.
echo Starting Bitcoin Sentiment Dashboard...
streamlit run app.py
pause
