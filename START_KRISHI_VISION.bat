@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 goto failed
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env. Edit Groq settings and PROJECT_CONTACT_EMAIL. Add credentials.json from Google Cloud, then restart this script.
  notepad ".env"
  goto end
)
python -m py_compile app.py
python -m unittest discover -s tests -v
if errorlevel 1 goto failed
python -m streamlit run app.py
goto end
:failed
echo Setup or test failed. Read the error above.
pause
:end
endlocal
