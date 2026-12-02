@echo off
title CabaiSehat Launcher
echo Menyalakan Backend Flask (port 5000) dan Frontend Vite (port 5173)...
start "CabaiSehat Backend (Flask)" cmd /k "cd /d "%~dp0backend" && if exist ".venv\Scripts\python.exe" (.venv\Scripts\python.exe app.py) else (python app.py)"
start "CabaiSehat Frontend (Vite)" cmd /k "cd /d "%~dp0frontend" && npm run dev"
echo Kedua jendela server telah dibuka. Tunggu sekitar 10 detik hingga model siap, lalu buka http://127.0.0.1:5173
