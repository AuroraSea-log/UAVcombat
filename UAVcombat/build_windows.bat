@echo off
setlocal
cd /d %~dp0
py -m pip install --upgrade pyinstaller
py -m pip install -e .
pyinstaller --noconfirm --clean --onefile --windowed --name UAVcombat --add-data "uavcombat\static;uavcombat\static" uavcombat_launcher.py
if errorlevel 1 exit /b 1
echo.
echo Built: dist\UAVcombat.exe
endlocal
