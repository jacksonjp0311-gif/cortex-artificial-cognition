$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Port = 8765
$Url = "http://127.0.0.1:$Port/index.html?v=14.0.0"
$ServerScript = Join-Path $Root 'server\cortex_server.py'

# If CORTEX is already listening on :8765, open the browser directly
$alreadyUp = $false
try {
  $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
  if ($resp.status -eq 'ok') { $alreadyUp = $true }
} catch {}

if ($alreadyUp) {
  Write-Host "CORTEX — Artificial Cognition is already running on $Url" -ForegroundColor Cyan
  Start-Process $Url
  exit 0
}

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py -ErrorAction SilentlyContinue }
if (-not $Python) {
  Write-Error 'Python 3 is required to run CORTEX — Artificial Cognition.'
  exit 1
}

Write-Host "Starting CORTEX — Artificial Cognition on $Url ..." -ForegroundColor Cyan
Start-Process $Url
if ($Python.Name -eq 'py.exe') {
  & py $ServerScript --host 127.0.0.1 --port $Port
} else {
  & python $ServerScript --host 127.0.0.1 --port $Port
}
