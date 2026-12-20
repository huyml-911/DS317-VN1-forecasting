@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
echo Dang mo dashboard web tai http://localhost:8501 ...
%PY% -m streamlit run dashboard_web\app.py --server.headless false --browser.gatherUsageStats false
pause
