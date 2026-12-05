@echo off
REM One-time setup on Windows:   setup.bat
cd /d "%~dp0"
if not exist .venv (py -3 -m venv .venv || python -m venv .venv)
call .venv\Scripts\activate.bat
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
if not exist starter-kit\packages git clone -q --depth 1 https://github.com/Neuraffica/flybrain starter-kit
python -m homing.live --dry-run --script hmg >nul && echo SETUP OK: simulated dog went home (see logs\runs\)
echo Next:  .venv\Scripts\activate   then   python run_dog.py
