@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0play.ps1" goto notextracted
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0play.ps1" %*
goto end
:notextracted
echo.
echo   請先解壓縮：在 zip 上按右鍵，選「解壓縮全部」，再執行解開後的 play.bat
echo   Please extract the zip first, then run play.bat again.
:end
echo.
pause
