Option Explicit
Dim files, shell, folder
Set files = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = files.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = folder
shell.Run "pyw -3.10 """ & folder & "\launch.pyw""", 1, False
