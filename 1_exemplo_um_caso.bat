@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p ID=Qual caso (numero) [3]: 
if "%ID%"=="" set ID=3
python exemplo.py --id %ID%
start "" "saida\exemplo_caso.png"
pause
