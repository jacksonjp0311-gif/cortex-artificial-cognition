param(
  [switch]$Silent,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Port = 8765
$HookPort = 8766
$ServerScript = Join-Path $Root 'server\cortex_server.py'
$HookScript = Join-Path $Root 'server\realtime_hook_server.py'

# Always read the latest version from pyproject.toml so the icon NEVER opens a stale version!
$LatestVer = '16.0.0'
$Pyproj = Join-Path $Root 'pyproject.toml'
if (Test-Path $Pyproj) {
  $m = Select-String -Path $Pyproj -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1
  if ($m) { $LatestVer = $m.Matches[0].Groups[1].Value }
}
$Url = "http://127.0.0.1:$Port/index.html?v=$LatestVer"

$LogDir = Join-Path $env:LOCALAPPDATA 'CORTEX-Studio'
if (-not (Test-Path $LogDir)) {
  New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Get-EndpointJson([string]$EndpointUrl) {
  try {
    return Invoke-RestMethod -Uri $EndpointUrl -TimeoutSec 4
  } catch {
    return $null
  }
}

function Test-EndpointOk([string]$EndpointUrl) {
  $resp = Get-EndpointJson $EndpointUrl
  return ($null -ne $resp -and $resp.status -eq 'ok')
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

# 1. Check :8765 health & version; if an OLD version is running, restart it cleanly!
$health = Get-EndpointJson "http://127.0.0.1:$Port/api/health"
$mainUp = ($null -ne $health -and $health.status -eq 'ok' -and $health.version -eq $LatestVer)
if ($null -ne $health -and $health.status -eq 'ok' -and $health.version -ne $LatestVer) {
  $stale = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match '^pythonw?\.exe$') -and ($_.CommandLine -match 'cortex_server\.py|realtime_hook_server\.py')
  }
  foreach ($sp in $stale) { Stop-Process -Id $sp.ProcessId -Force }
  Start-Sleep -Milliseconds 400
  $mainUp = $false
}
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

# 2. Start live Multi-Model PyTorch Hook & .ctx Cartridge Engine (:8766) silently in background
# Prefer GPU-accelerated ROCm/CUDA venv if installed (e.g. ~/cx-gpu or .forge-gpu), falling back cleanly to .forge-env (CPU)!
$hookUp = Test-EndpointOk "http://127.0.0.1:$HookPort/health"
$GpuHomePyw = Join-Path $env:USERPROFILE 'cx-gpu\Scripts\pythonw.exe'
$GpuHomePy  = Join-Path $env:USERPROFILE 'cx-gpu\Scripts\python.exe'
$GpuLocPyw  = Join-Path $Root '.forge-gpu\Scripts\pythonw.exe'
$GpuLocPy   = Join-Path $Root '.forge-gpu\Scripts\python.exe'
$ForgePyw   = Join-Path $Root '.forge-env\Scripts\pythonw.exe'
$ForgePy    = Join-Path $Root '.forge-env\Scripts\python.exe'
$HookBin = @(
  $GpuHomePyw, $GpuHomePy, $GpuLocPyw, $GpuLocPy, $ForgePyw, $ForgePy
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if ((-not $hookUp) -and $HookBin -and (Test-Path $HookScript)) {
  $env:PYTHONIOENCODING = 'utf-8'
  Start-Process -FilePath $HookBin `
    -ArgumentList @("`"$HookScript`"", '--host', '127.0.0.1', '--port', "$HookPort", '--device', 'auto') `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir 'hook-8766.out.log') `
    -RedirectStandardError (Join-Path $LogDir 'hook-8766.err.log')
}

# 3. Open CORTEX Studio cleanly in default browser (zero terminal window!)
if (-not $Silent) {
  Write-Host "CORTEX Studio v$LatestVer running silently in background at $Url" -ForegroundColor Cyan
}
if (-not $NoBrowser) {
  Start-Process $Url
}
exit 0
