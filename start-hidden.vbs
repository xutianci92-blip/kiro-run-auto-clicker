Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
appDir = fso.GetParentFolderName(WScript.ScriptFullName)
script = fso.BuildPath(appDir, "kiro_fast_clicker.py")

shell.Run "pythonw """ & script & """", 0, False
