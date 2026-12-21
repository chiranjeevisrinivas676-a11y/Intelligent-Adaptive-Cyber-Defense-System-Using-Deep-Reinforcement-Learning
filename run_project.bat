@echo off
title Cyber Defense RL - setup and run
cd /d "%~dp0"

set PY=python
where py >nul 2>nul && set PY=py -3
%PY% --version
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 from python.org and tick "Add Python to PATH".
  pause
  exit /b 1
)

if not exist venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv venv
  if errorlevel 1 ( pause & exit /b 1 )
)
call venv\Scripts\activate.bat

echo.
echo Installing libraries - the first time takes a few minutes...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Library install failed. Send a screenshot of this window to Claude.
  pause
  exit /b 1
)

python -c "import joblib; joblib.load('models/detector.joblib'); from stable_baselines3 import DQN, PPO; DQN.load('models/dqn_agent', device='cpu'); PPO.load('models/ppo_agent', device='cpu')" >nul 2>nul
if errorlevel 1 (
  echo.
  echo Retraining models for your library versions - about 5 minutes...
  python run_all.py
  if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo Starting the dashboard at http://localhost:8502  (close this window to stop it)
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8502"
python -m streamlit run dashboard\app.py --server.headless true --server.port 8502
pause
