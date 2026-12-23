# Start ModelWatch locally (Backend on :8000, Frontend on :5173)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Starting ModelWatch Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -WorkingDirectory "$Root\backend" -FilePath "$Root\backend\.venv\Scripts\uvicorn.exe" -ArgumentList "app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting ModelWatch Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
Start-Process -WorkingDirectory "$Root\frontend" -FilePath "npm.cmd" -ArgumentList "run dev"

Write-Host "ModelWatch is booting. Open http://127.0.0.1:5173 in your browser." -ForegroundColor Green
