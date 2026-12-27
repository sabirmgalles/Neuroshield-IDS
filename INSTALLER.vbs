Set s = CreateObject("WScript.Shell")
d = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
s.CurrentDirectory = d
MsgBox "Installation NeuroShield (Internet, quelques minutes). OK puis attendez."
r = s.Run("cmd /c python -m venv .venv && .venv\Scripts\python -m pip install -r app\requirements.txt > install.log 2>&1", 0, True)
If r <> 0 Then
  MsgBox "Erreur. Installez Python 3 (cochez Add to PATH). Voir install.log"
  WScript.Quit
End If
Set l = s.CreateShortcut(s.SpecialFolders("Desktop") & "\NeuroShield.lnk")
l.TargetPath = d & "\.venv\Scripts\pythonw.exe"
l.Arguments = """" & d & "\app\server.py"""
l.WorkingDirectory = d
l.IconLocation = d & "\app\icon.ico"
l.Save
MsgBox "Termine : double-cliquez sur l'icone NeuroShield du Bureau."
