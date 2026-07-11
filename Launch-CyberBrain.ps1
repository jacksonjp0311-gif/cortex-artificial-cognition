$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Port = 8765
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py -ErrorAction SilentlyContinue }
if ($Python) {
  Start-Process "http://localhost:$Port/index.html"
  if ($Python.Name -eq 'py.exe') { & py -m http.server $Port }
  if ($Python.Name -ne 'py.exe') { & python -m http.server $Port }
  exit
}
Start-Process (Join-Path $Root 'index.html')
Write-Host 'Python was not found. Opened index.html directly; internet access is still required.'
