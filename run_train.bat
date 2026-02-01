@echo off
cd /d "%~dp0"
echo Running full pipeline: tweets -> BERT -> LSTM...
python train.py
echo.
echo Done! Run 'streamlit run app.py' or run_app.bat to launch the UI.
pause
