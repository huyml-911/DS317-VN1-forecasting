@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
echo Dang mo dashboard web tai http://localhost:8502 ...
%PY% -m streamlit run dashboard_web\app_ky_thuat.py --server.port 8502 --server.headless false --browser.gatherUsageStats false
pause
