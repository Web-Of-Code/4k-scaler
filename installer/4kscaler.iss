; 4K Scaler installer (Inno Setup 6). Build: powershell -File installer\build-installer.ps1
#define AppName "4K Scaler"
#define AppVersion "1.0.0"
#define AppPublisher "Your Name Here"
#define AppExe "4kscaler.exe"
; CPU-only variant: iscc /DCPU=1 (see build-installer.ps1 -Cpu)
#ifdef CPU
  #define Suffix " (CPU)"
  #define IdTail "2"
  #define OutName "4kscaler-cpu-setup"
  #define DistDir "..\dist-cpu\4kscaler"
#else
  #define Suffix ""
  #define IdTail "1"
  #define OutName "4kscaler-setup"
  #define DistDir "..\dist\4kscaler"
#endif

[Setup]
AppId={{7B2E5C1A-3F4D-4C86-9A0E-45CA1E00000{#IdTail}}
AppName={#AppName}{#Suffix}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppName}{#Suffix}
DefaultGroupName={#AppName}{#Suffix}
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#AppExe}
SetupIconFile=..\assets\logo.ico
OutputDir=Output
OutputBaseFilename={#OutName}
Compression=lzma2/fast
SolidCompression=no
; CUDA payload is ~5 GB: a single setup.exe cannot exceed 2 GB, so split into setup.exe + .bin slices
#ifndef CPU
DiskSpanning=yes
DiskSliceSize=2000000000
#endif
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[CustomMessages]
english.DesktopIcon=Create a &desktop shortcut
english.LaunchApp=Launch {#AppName}
french.DesktopIcon=Créer un raccourci sur le &Bureau
french.LaunchApp=Lancer {#AppName}
spanish.DesktopIcon=Crear un acceso directo en el &Escritorio
spanish.LaunchApp=Iniciar {#AppName}

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"; Flags: unchecked

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}{#Suffix}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}{#Suffix}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchApp}"; Flags: nowait postinstall skipifsilent

[Registry]
; app default language = installer language; kept if the user already chose one in the app
Root: HKCU; Subkey: "Software\4KScaler\4KScaler"; ValueType: string; ValueName: "language"; ValueData: "{code:AppLang}"; Flags: createvalueifdoesntexist uninsdeletekeyifempty

[Code]
function AppLang(Param: String): String;
begin
  if ActiveLanguage = 'french' then Result := 'fr'
  else if ActiveLanguage = 'spanish' then Result := 'es'
  else Result := 'en';
end;
