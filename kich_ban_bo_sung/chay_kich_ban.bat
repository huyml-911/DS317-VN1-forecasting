@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
echo Chay cac kich ban bo sung VN1. Neu bi ngat, nhap dup lai file nay de chay tiep tu cho dung.
echo.
%PY% kich_ban\a3_che_va_dien.py --du-lieu clean\vn1_long.parquet --ra ket_qua_kich_ban\A3
%PY% kich_ban\chay_kich_ban.py %*
if errorlevel 1 (
  echo.
  echo CO LOI. Gui file ket_qua_kich_ban\nhat_ky.txt hoac chup man hinh cho truong nhom.
) else (
  echo.
  echo Xong. Gui lai file ket_qua_kich_ban\ket_qua_gui_lai.zip cho truong nhom.
)
pause
