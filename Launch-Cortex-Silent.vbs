' CORTEX Studio v16.0.0 — Zero-Flash Silent Background Launcher
' Executed via wscript.exe so NO Command Prompt or PowerShell console ever appears.
Option Explicit
Dim fso, shell, root, psScript, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
psScript = root & "\Launch-Cortex-AC.ps1"
cmd = "powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File """ & psScript & """ -Silent"
shell.Run cmd, 0, False
