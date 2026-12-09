param(
  [switch]$NoLaunch
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetCmd = Join-Path $Root 'Launch-Cortex-AC.cmd'
$IconPath = Join-Path $Root 'assets\cortex-icon.ico'

if (-not (Test-Path $TargetCmd)) {
  throw "Missing launcher: $TargetCmd"
}
if (-not (Test-Path $IconPath)) {
  throw "Missing application icon: $IconPath"
}

$Desktop = [Environment]::GetFolderPath('Desktop')
$StartMenu = Join-Path ([Environment]::GetFolderPath('Programs')) 'CORTEX — Artificial Cognition.lnk'
$DesktopLink = Join-Path $Desktop 'CORTEX — Artificial Cognition.lnk'

$WshShell = New-Object -ComObject WScript.Shell
foreach ($LinkPath in @($DesktopLink, $StartMenu)) {
  $Shortcut = $WshShell.CreateShortcut($LinkPath)
  $Shortcut.TargetPath = $TargetCmd
  $Shortcut.WorkingDirectory = $Root
  $Shortcut.IconLocation = "$IconPath,0"
  $Shortcut.WindowStyle = 7  # Minimized launcher console so browser takes focus cleanly
  $Shortcut.Description = 'CORTEX — Artificial Cognition v0.2.0 (Local AI Telemetry & Probing Lab)'
  $Shortcut.Save()
}

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  CORTEX — Artificial Cognition v0.2.0 Installed!" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Desktop Icon:    $DesktopLink"
Write-Host "  Start Menu Icon: $StartMenu"
Write-Host "  Custom Icon:     $IconPath"
Write-Host ""

if (-not $NoLaunch) {
  & (Join-Path $Root 'Launch-Cortex-AC.ps1')
}
