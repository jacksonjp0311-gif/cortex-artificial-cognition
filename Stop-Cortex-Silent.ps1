# Cleanly stops ONLY the silent background CORTEX Studio servers (:8765 & :8766).
# Never touches llama-server.exe (:8082) or any other local service.
$ErrorActionPreference = 'SilentlyContinue'
$procs = Get-CimInstance Win32_Process | Where-Object {
  ($_.Name -match '^pythonw?\.exe$') -and
  ($_.CommandLine -match 'cortex_server\.py|realtime_hook_server\.py')
}
$count = 0
foreach ($p in $procs) {
  Stop-Process -Id $p.ProcessId -Force
  $count++
}
Write-Host "Stopped $count silent CORTEX Studio background process(es)." -ForegroundColor Cyan
