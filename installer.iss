#define AppVer "0.4"
[Setup]
AppId={{6E7B2C1A-4F7D-4B8E-9C1A-3F5D7E9A1B2C}
AppName=사진 분별기
AppVersion={#AppVer}
AppPublisher=이덕용
DefaultDirName={localappdata}\Programs\PhotoSorter
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=installer
OutputBaseFilename=PhotoSorter-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\PhotoSorter.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
#if FileExists(AddBackslash(CompilerPath) + "Languages\Korean.isl")
Name: "ko"; MessagesFile: "compiler:Languages\Korean.isl"
#else
Name: "en"; MessagesFile: "compiler:Default.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "바탕화면에 아이콘 만들기"

[Files]
Source: "dist\PhotoSorter\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion createallsubdirs

[Icons]
Name: "{autoprograms}\사진 분별기"; Filename: "{app}\PhotoSorter.exe"
Name: "{autodesktop}\사진 분별기"; Filename: "{app}\PhotoSorter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PhotoSorter.exe"; Description: "지금 실행"; Flags: nowait postinstall skipifsilent
