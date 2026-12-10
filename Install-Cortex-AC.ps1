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
  $Shortcut.Description = 'CORTEX — Artificial Cognition v15.1.0 (The Geometry of Neural Memory: Full-Rank N>d Spectral Thin Shells 41.3x Null, 7.61B 22.84x Bilateral K-FAC, Llama->Qwen Weight Teleportation p=5e-6 & University Monograph PDF)'
  $Shortcut.Save()
}

# Notify Windows Explorer to refresh shortcut icons immediately
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class ShellIconRefresh {
    [DllImport("shell32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern void SHChangeNotify(int wEventId, int uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
"@ -ErrorAction SilentlyContinue
try { [ShellIconRefresh]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero) } catch {}

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  CORTEX — Artificial Cognition v15.1.0 Installed!" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Desktop Icon:    $DesktopLink"
Write-Host "  Start Menu Icon: $StartMenu"
Write-Host "  Custom Icon:     $IconPath"
Write-Host ""

if (-not $NoLaunch) {
  & (Join-Path $Root 'Launch-Cortex-AC.ps1')
}
