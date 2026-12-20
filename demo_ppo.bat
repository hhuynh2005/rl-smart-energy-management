@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist "venv\Scripts\python.exe" set "PY_EXE=venv\Scripts\python.exe"
if "%PY_EXE%"=="" if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

if "%PY_EXE%"=="" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python. Vui long cai Python 3.10+ roi chay lai.
        pause
        exit /b 1
    )
    python -c "import fastapi, uvicorn, torch, gymnasium, stable_baselines3" >nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=python"
    ) else (
        echo [CAI DAT] Chua co venv, dang tao moi truong ao va cai thu vien tu requirements.txt...
        python -m venv venv
        if errorlevel 1 (
            echo [LOI] Khong tao duoc venv.
            pause
            exit /b 1
        )
        set "PY_EXE=venv\Scripts\python.exe"
        "%PY_EXE%" -m pip install --upgrade pip
        "%PY_EXE%" -m pip install -r requirements.txt
        if errorlevel 1 (
            echo [LOI] Cai thu vien that bai. Kiem tra ket noi mang hoac Python version.
            pause
            exit /b 1
        )
    )
)

if not defined SEMS_PPO_CHECKPOINT if exist "runs\ppo_final\ppo_seed0\best.zip" set "SEMS_PPO_CHECKPOINT=%CD%\runs\ppo_final\ppo_seed0\best.zip"
if not defined SEMS_PPO_CHECKPOINT if exist "assets\ppo_demo_seed0.pt" set "SEMS_PPO_CHECKPOINT=%CD%\assets\ppo_demo_seed0.pt"

echo =====================================================================
echo  SEMS-RL DEMO 1-CLICK - KHUON VIEN DAI HOC THUY LOI 3D ^& PPO-CLIP
echo =====================================================================
echo  Python      : %PY_EXE%
if defined SEMS_PPO_CHECKPOINT echo  Checkpoint  : %SEMS_PPO_CHECKPOINT%
echo  Che do mac  : PPO ^(AI^) ^| Toc do 4x ^| Tu dong chay vong lap 24h
echo  Trinh duyet se tu dong mo khi may chu san sang.
echo  Nhan Ctrl+C hoac dong cua so nay de dung demo.
echo =====================================================================
echo.

"%PY_EXE%" -B server.py --open "/?pol=ppo&autoplay=1&speed=4"
if errorlevel 1 (
    echo.
    echo [CANH BAO] May chu dung dot ngot ^(ma loi %ERRORLEVEL%^).
    pause
)
