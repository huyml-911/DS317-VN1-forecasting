@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
echo Chay thu (it du lieu, so khong dung de bao cao) de kiem tra may chay duoc...
echo.
%PY% kich_ban\chay_kich_ban.py --thu
if errorlevel 1 (
  echo.
  echo CO LOI. Gui file ket_qua_kich_ban_thu\nhat_ky.txt hoac chup man hinh cho truong nhom.
) else (
  echo.
  echo Chay thu xong, may chay duoc. Tiep theo: nhap dup chay_kich_ban.bat de chay that.
)
pause
