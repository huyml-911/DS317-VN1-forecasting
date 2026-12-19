@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
echo Dang chay luong du bao (duoi 3 phut)...
cd /d "%~dp0.."
set PY=python
where python >nul 2>nul || set PY=py -3
%PY% scripts\15_du_bao_demo.py > bi_giam_sat\nhat_ky_du_bao.txt 2>&1
type bi_giam_sat\nhat_ky_du_bao.txt
echo.
echo Xong. Mo Power BI va bam Lam moi.
pause
