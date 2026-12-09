$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Port = 8765
$ServerScript = Join-Path $Root 'server\cortex_server.py'

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py -ErrorAction SilentlyContinue }
if (-not $Python) {
  Write-Error 'Python 3 is required to run CORTEX — Artificial Cognition v0.1.0.'
  exit 1
}

Write-Host "Starting CORTEX — Artificial Cognition v0.1.0 on http://127.0.0.1:$Port/ ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:$Port/index.html"
if ($Python.Name -eq 'py.exe') {
  & py $ServerScript --host 127.0.0.1 --port $Port
} else {
  & python $ServerScript --host 127.0.0.1 --port $Port
}
