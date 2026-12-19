@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
echo [1/3] Cai thu vien Python (scikit-learn 1.8.0, chronos-forecasting 2.3.2, ...)
%PY% -m pip install -r requirements.txt
echo.
echo [2/3] Neu may co card NVIDIA: cai torch ban GPU (bo qua neu khong co card NVIDIA)
nvidia-smi >nul 2>nul && %PY% -m pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126
echo.
echo [3/3] Tai trong so Chronos-2 (khoang 460 MB, chi can mot lan)
if exist "mo_hinh\chronos-2\config.json" (echo Da co trong so Chronos-2, bo qua.) else (%PY% -c "from huggingface_hub import snapshot_download; snapshot_download('amazon/chronos-2', local_dir=r'mo_hinh\chronos-2')")
echo.
%PY% -c "import sklearn, torch; print('scikit-learn', sklearn.__version__, '| torch', torch.__version__, '| GPU:', torch.cuda.is_available())"
echo Xong. Tiep theo: nhap dup chay_thu.bat de kiem tra may.
pause
