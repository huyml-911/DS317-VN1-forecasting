@echo off
rem Dashboard VN1: chuẩn bị dữ liệu rồi mở http://127.0.0.1:8600
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if "%VN1_DIR%"=="" if exist "%~dp0..\goi_demo_VN1\VN1" set VN1_DIR=%~dp0..\goi_demo_VN1\VN1
if "%VN1_DIR%"=="" set VN1_DIR=C:\Users\Public\Documents\UIT\UIT\DS317\VN1
python chuan_bi_du_lieu.py
start "" http://127.0.0.1:8600
python server.py
pause
