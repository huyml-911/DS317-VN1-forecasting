@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
echo Huan luyen va luu mo hinh (chay mot lan, khoang 5-10 phut). Vui long doi...
cd /d "%~dp0.."
set PY=python
where python >nul 2>nul || set PY=py -3
%PY% scripts\14_luu_mo_hinh.py > bi_giam_sat\nhat_ky_huan_luyen.txt 2>&1
type bi_giam_sat\nhat_ky_huan_luyen.txt
echo.
echo Xong. Mo Power BI va bam Lam moi.
pause
