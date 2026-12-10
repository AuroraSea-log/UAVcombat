@echo off
setlocal
if not exist "%~dp0uavcombat3d\static\index.html" (
  echo Please extract the entire ZIP before starting.
  pause
  exit /b 1
)
start "" "%~dp0uavcombat3d\static\index.html"
exit /b
