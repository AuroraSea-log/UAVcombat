@echo off
setlocal
set "UAV_PYTHON=%USERPROFILE%\miniconda3\envs\A1\python.exe"
if not exist "%UAV_PYTHON%" set "UAV_PYTHON=python"
pushd "%~dp0UAVcombat"
echo Starting UAVcombat web console...
"%UAV_PYTHON%" -m uavcombat
popd
endlocal
