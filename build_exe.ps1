# Сборка Windows-программы без установки Python у пользователя.
# Запускать из папки проекта в PowerShell:

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller

if (Test-Path dist) { Remove-Item -Recurse -Force dist }
if (Test-Path build) { Remove-Item -Recurse -Force build }

python -m PyInstaller `
  --noconfirm `
  --clean `
  --windowed `
  --name "InfusoriaStop" `
  --collect-all cv2 `
  --collect-all numpy `
  --hidden-import matplotlib.backends.backend_tkagg `
  find_stop_gui.py

Write-Host ""
Write-Host "Готово. Программа:"
Write-Host (Join-Path $PSScriptRoot "dist\InfusoriaStop\InfusoriaStop.exe")
