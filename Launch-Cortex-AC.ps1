param(
  [switch]$Silent,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Port = 8765
$HookPort = 8766
$Url = "http://127.0.0.1:$Port/index.html?v=16.0.1"
$ServerScript = Join-Path $Root 'server\cortex_server.py'
$HookScript = Join-Path $Root 'server\realtime_hook_server.py'

$LogDir = Join-Path $env:LOCALAPPDATA 'CORTEX-Studio'
if (-not (Test-Path $LogDir)) {
  New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Test-EndpointOk([string]$EndpointUrl) {
  try {
    $resp = Invoke-RestMethod -Uri $EndpointUrl -TimeoutSec 2
    return ($resp.status -eq 'ok')
  } catch {
    return $false
  }
}

function Resolve-PythonW {
  $pyw = Get-Command pythonw.exe -ErrorAction SilentlyContinue
  if ($pyw) { return $pyw.Source }
  $py = Get-Command python.exe -ErrorAction SilentlyContinue
  if ($py) {
    $cand = Join-Path (Split-Path -Parent $py.Source) 'pythonw.exe'
    if (Test-Path $cand) { return $cand }
    return $py.Source
  }
  return $null
}

# 1. Start main Observatory + Studio API server (:8765) silently if not already listening
$mainUp = Test-EndpointOk "http://127.0.0.1:$Port/api/health"
if (-not $mainUp) {
  $Pyw = Resolve-PythonW
  if (-not $Pyw) {
    if (-not $Silent) { Write-Error 'Python 3 is required to run CORTEX Studio.' }
    exit 1
  }
  $env:PYTHONIOENCODING = 'utf-8'
  Start-Process -FilePath $Pyw `
    -ArgumentList @("`"$ServerScript`"", '--host', '127.0.0.1', '--port', "$Port") `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir 'server-8765.out.log') `
    -RedirectStandardError (Join-Path $LogDir 'server-8765.err.log')

  # Wait cleanly up to 8 seconds for :8765 to bind before opening browser
  for ($i = 0; $i -lt 32; $i++) {
    Start-Sleep -Milliseconds 250
    if (Test-EndpointOk "http://127.0.0.1:$Port/api/health") {
      $mainUp = $true
      break
    }
  }
}

# 2. Start live Multi-Model PyTorch Hook & .ctx Cartridge Engine (:8766) silently in background if available
$hookUp = Test-EndpointOk "http://127.0.0.1:$HookPort/health"
$ForgePyw = Join-Path $Root '.forge-env\Scripts\pythonw.exe'
$ForgePy = Join-Path $Root '.forge-env\Scripts\python.exe'
$HookBin = if (Test-Path $ForgePyw) { $ForgePyw } elseif (Test-Path $ForgePy) { $ForgePy } else { $null }

if ((-not $hookUp) -and $HookBin -and (Test-Path $HookScript)) {
  $env:PYTHONIOENCODING = 'utf-8'
  Start-Process -FilePath $HookBin `
    -ArgumentList @("`"$HookScript`"", '--host', '127.0.0.1', '--port', "$HookPort") `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir 'hook-8766.out.log') `
    -RedirectStandardError (Join-Path $LogDir 'hook-8766.err.log')
}

# 3. Open CORTEX Studio cleanly in default browser (zero terminal window!)
if (-not $Silent) {
  Write-Host "CORTEX Studio v16.0.0 running silently in background at $Url" -ForegroundColor Cyan
}
if (-not $NoBrowser) {
  Start-Process $Url
}
exit 0
