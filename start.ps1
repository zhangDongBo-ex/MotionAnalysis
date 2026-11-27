param([int]$Port = 8765, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Missing .venv. Follow README.md to install Python dependencies first.'
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'dist\index.html'))) {
    throw 'Missing frontend build. Run npm.cmd install and npm.cmd run build first.'
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw 'FFmpeg must be on PATH.' }
if (-not (Get-Command ffprobe -ErrorAction SilentlyContinue)) { throw 'ffprobe must be on PATH.' }
$url = "http://127.0.0.1:$Port"
Write-Host "MotionAnalysis: $url"
Write-Host 'Press Ctrl+C to stop. Videos and reviews remain in data/.'
if (-not $NoBrowser) { Start-Process $url }
& $pythonExe -m uvicorn backend.app:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
