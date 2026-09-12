@echo off
setlocal
cd /d %~dp0
py -m pip install --upgrade pyinstaller
py -m pip install -e ".[torch]"
pyinstaller --noconfirm --clean --onefile --windowed --name UAVcombat_Torch --add-data "uavcombat\static;uavcombat\static" --add-data "models;models" --collect-all torch uavcombat_launcher.py
if errorlevel 1 exit /b 1
echo.
echo Built: dist\UAVcombat_Torch.exe
endlocal
