@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Metodos simplificados (Broms, Miche, nh + Matlock ^& Reese, Hetenyi) x p-y...
python comparar_metodos.py
start "" "saida\figuras"
pause
