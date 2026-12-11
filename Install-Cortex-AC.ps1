param(
  [switch]$NoLaunch
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$SilentVbs = Join-Path $Root 'Launch-Cortex-Silent.vbs'
$IconV16 = Join-Path $Root 'assets\cortex-studio-v16.ico'
$IconFallback = Join-Path $Root 'assets\cortex-icon.ico'
$IconPath = if (Test-Path $IconV16) { $IconV16 } else { $IconFallback }
$WScript = Join-Path $env:WINDIR 'System32\wscript.exe'

if (-not (Test-Path $SilentVbs)) {
  throw "Missing silent launcher: $SilentVbs"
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
  $Shortcut.TargetPath = $WScript
  $Shortcut.Arguments = "//nologo `"$SilentVbs`""
  $Shortcut.WorkingDirectory = $Root
  $Shortcut.IconLocation = "$IconPath,0"
  $Shortcut.WindowStyle = 7
  $Shortcut.Description = 'CORTEX Studio v16.0.0 — Silent Glass-Box AI Creator, Weight Editor, Signed .ctx Cognitive Cartridges, Recursive Bilateral K-FAC, Genesis Lab & Spectral MRI'
  $Shortcut.Save()
}

# Notify Windows Explorer to refresh desktop & Start Menu icon cache immediately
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
Write-Host "  CORTEX Studio v16.0.0 Installed (Silent Mode)!" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Desktop Icon:    $DesktopLink"
Write-Host "  Start Menu Icon: $StartMenu"
Write-Host "  Custom Icon:     $IconPath"
Write-Host "  Launch Mode:     Zero-console background (:8765 + :8766)"
Write-Host ""

if (-not $NoLaunch) {
  Start-Process -FilePath $WScript -ArgumentList @('//nologo', "`"$SilentVbs`"")
}
