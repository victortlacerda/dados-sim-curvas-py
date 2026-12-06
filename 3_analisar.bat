@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Analises F1-F6 e surrogate de ML...
python analisar.py
start "" "saida\figuras"
pause
