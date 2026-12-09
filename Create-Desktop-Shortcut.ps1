$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Desktop = [Environment]::GetFolderPath('Desktop')
$ShortcutPath = Join-Path $Desktop 'CORTEX — Artificial Cognition.lnk'
$TargetCmd = Join-Path $Root 'Launch-Cortex-AC.cmd'
$IconPath = Join-Path $Root 'assets\cortex-icon.ico'

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $TargetCmd
$Shortcut.WorkingDirectory = $Root
$Shortcut.IconLocation = "$IconPath,0"
$Shortcut.Description = 'CORTEX — Artificial Cognition v0.1.0 (Local Research Workbench)'
$Shortcut.Save()

Write-Host "Created desktop shortcut: $ShortcutPath" -ForegroundColor Cyan
Write-Host "Icon: $IconPath" -ForegroundColor DarkCyan
