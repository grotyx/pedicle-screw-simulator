; This bootstrapper always installs the latest release on the update server,
; regardless of the bootstrapper's own version in the download filename.
#ifndef AppVersion
  #error AppVersion must be defined (/DAppVersion=...)
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
; Keep the same installation identity as PedicleScrewSimulator.iss.
AppId={{7FC11677-0A42-427F-A57C-60FED2B6B1FD}
AppName=RadWright Screw
AppVersion={code:ReleaseVersion}
AppVerName=RadWright Screw {code:ReleaseVersion}
AppPublisher=Sang-Min Park
AppPublisherURL=https://github.com/grotyx/pedicle-screw-simulator
PrivilegesRequired=lowest
DefaultDirName={autopf}\RadWright Screw
DefaultGroupName=RadWright Screw
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\PedicleScrewSimulator.exe
LicenseFile=..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=RadWright-Screw-{#AppVersion}-Windows-x64-WebSetup
#if Ver >= EncodeVer(6, 3, 0)
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#else
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
#endif
MinVersion=10.0
WizardStyle=modern
SetupIconFile=icons\radwright-screw.ico
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"

[CustomMessages]
english.WebDownload=Download RadWright Screw
korean.WebDownload=RadWright Screw 다운로드
english.WebDownloadDescription=Getting the latest release from the update server.
korean.WebDownloadDescription=업데이트 서버에서 최신 버전을 받습니다.
english.WebConfirm=RadWright Screw %1 needs a %2 MB download. Start downloading?
korean.WebConfirm=RadWright Screw %1 설치에 %2 MB를 내려받아야 합니다. 다운로드를 시작할까요?
english.WebCancelled=The download was cancelled.
korean.WebCancelled=다운로드를 취소했습니다.
english.WebPrepareError=Could not prepare RadWright Screw for installation.%n%n%1
korean.WebPrepareError=RadWright Screw 설치를 준비하지 못했습니다.%n%n%1
english.WebBadIndex=The release download index is invalid.
korean.WebBadIndex=다운로드 목록이 올바르지 않습니다.
english.WebNoSpace=Setup needs %1 MB of free space at %2.
korean.WebNoSpace=설치하려면 %2에 %1 MB의 여유 공간이 필요합니다.
english.WebStage=Extracting the downloaded layers...
korean.WebStage=내려받은 레이어의 압축을 풉니다...
english.WebVerify=Checking the installed files...
korean.WebVerify=설치된 파일을 확인합니다...
english.WebOldFiles=Could not remove the previous installation's files. Close RadWright Screw and try again.
korean.WebOldFiles=이전 설치 파일을 삭제하지 못했습니다. RadWright Screw를 닫고 다시 시도하십시오.
english.WebManifestFailed=Could not save the installed release manifest.
korean.WebManifestFailed=설치한 버전의 업데이트 목록을 저장하지 못했습니다.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Invalidate the old manifest before replacing its files.
Type: files; Name: "{app}\components.json"; AfterInstall: CheckOldManifestRemoved
Type: filesandordirs; Name: "{app}\_internal"; AfterInstall: CheckOldRuntimeRemoved

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"
Type: files; Name: "{app}\components.json"

[Files]
Source: "WebSetupLayers.ps1"; Flags: dontcopy
Source: "{tmp}\staged\*"; DestDir: "{app}"; Flags: external ignoreversion recursesubdirs createallsubdirs
Source: "{tmp}\components.json"; DestDir: "{app}"; Flags: external ignoreversion; BeforeInstall: VerifyInstalledFiles; AfterInstall: VerifyManifestInstalled

[Icons]
Name: "{group}\RadWright Screw"; Filename: "{app}\PedicleScrewSimulator.exe"
Name: "{group}\{cm:UninstallProgram,RadWright Screw}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\RadWright Screw"; Filename: "{app}\PedicleScrewSimulator.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PedicleScrewSimulator.exe"; Description: "{cm:LaunchProgram,RadWright Screw}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UpdateURL = 'https://dl.spinemetrics.sangmin.me/radwright-screw';
  SpaceMargin = 256 * 1024 * 1024;

var
  DownloadPage: TDownloadWizardPage;
  ProgressPage: TOutputMarqueeProgressWizardPage;
  TargetVersion, ManifestHash: String;

function ReleaseVersion(Param: String): String;
begin
  Result := TargetVersion;
  if Result = '' then
    Result := '{#AppVersion}';
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(CustomMessage('WebDownload'),
    CustomMessage('WebDownloadDescription'), nil);
  ProgressPage := CreateOutputMarqueeProgressPage(CustomMessage('WebDownload'), '');
end;

function TakeField(var Line: String): String;
var
  Delimiter: Integer;
begin
  Delimiter := Pos(' ', Line);
  if Delimiter = 0 then
    RaiseException(CustomMessage('WebBadIndex'));
  Result := Copy(Line, 1, Delimiter - 1);
  Delete(Line, 1, Delimiter);
end;

function ParseSize(const Field: String): Int64;
var
  I: Integer;
begin
  Result := 0;
  if (Length(Field) = 0) or (Length(Field) > 12) then
    RaiseException(CustomMessage('WebBadIndex'));
  for I := 1 to Length(Field) do begin
    if (Field[I] < '0') or (Field[I] > '9') then
      RaiseException(CustomMessage('WebBadIndex'));
    Result := Result * 10 + Ord(Field[I]) - Ord('0');
  end;
end;

function IsHex(const Value: String; Digits: Integer): Boolean;
var
  I: Integer;
begin
  Result := False;
  if Length(Value) <> Digits then
    Exit;
  for I := 1 to Digits do
    if Pos(Value[I], '0123456789abcdef') = 0 then
      Exit;
  Result := True;
end;

function Megabytes(Bytes: Int64): String;
begin
  Result := IntToStr((Bytes + 999999) div 1000000);
end;

procedure RequireSpace(const Path: String; Bytes: Int64);
var
  Free, Total: Int64;
begin
  if not GetSpaceOnDisk64(Path, Free, Total) then
    Free := 0;
  if Free < Bytes then
    RaiseException(FmtMessage(CustomMessage('WebNoSpace'), [Megabytes(Bytes), Path]));
end;

procedure RunLayerScript(const Mode, Status: String);
var
  ExitCode: Integer;
  Detail: AnsiString;
  ErrorFile: String;
begin
  ErrorFile := ExpandConstant('{tmp}\layer-error.txt');
  DeleteFile(ErrorFile);
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' +
    ExpandConstant('{tmp}\WebSetupLayers.ps1') + '" -Mode ' + Mode +
    ' -InstallDir "' + ExpandConstant('{app}\.') + '"',
    '', SW_HIDE, ewWaitUntilTerminated, ExitCode) then
    RaiseException(Status + ' ' + SysErrorMessage(ExitCode));
  if ExitCode <> 0 then begin
    if not LoadStringFromFile(ErrorFile, Detail) then
      Detail := 'PowerShell exit code ' + IntToStr(ExitCode);
    RaiseException(Status + ' ' + Trim(String(Detail)));
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Lines: TArrayOfString;
  I: Integer;
  Archive, Hash, Name, DestDrive, TempDir, Summary: String;
  Size, TotalBytes: Int64;
begin
  Result := '';
  try
    TempDir := ExpandConstant('{tmp}');
    DestDrive := AddBackslash(ExtractFileDrive(WizardDirValue));
    if DirExists(TempDir + '\staged') then
      if not DelTree(TempDir + '\staged', True, True, True) then
        RaiseException(CustomMessage('WebOldFiles'));
    DownloadPage.Clear;
    DownloadPage.Add(UpdateURL + '/latest/components.json', 'components.json', '');
    DownloadPage.Show;
    try
      DownloadPage.Download;
      ManifestHash := Lowercase(GetSHA256OfFile(TempDir + '\components.json'));
      DownloadPage.Clear;
      DownloadPage.Add(UpdateURL + '/latest/web-' + ManifestHash + '.txt', 'web-index.txt', '');
      DownloadPage.Download;
    finally
      DownloadPage.Hide;
    end;

    if not LoadStringsFromFile(TempDir + '\web-index.txt', Lines) then
      RaiseException(CustomMessage('WebBadIndex'));
    if GetArrayLength(Lines) <> 4 then
      RaiseException(CustomMessage('WebBadIndex'));

    DownloadPage.Clear;
    TotalBytes := 0;
    for I := 1 to 3 do begin
      Hash := Lines[I];
      Archive := TakeField(Hash);
      Size := ParseSize(TakeField(Hash));
      if Pos('layers/', Archive) <> 1 then
        RaiseException(CustomMessage('WebBadIndex'));
      Name := Copy(Archive, 8, Length(Archive));
      if Pos('cuda-', Name) = 1 then
        Delete(Name, 1, 5)
      else if Pos('runtime-', Name) = 1 then
        Delete(Name, 1, 8)
      else if Pos('app-', Name) = 1 then
        Delete(Name, 1, 4)
      else
        RaiseException(CustomMessage('WebBadIndex'));
      if (Length(Name) <> 20) or (Copy(Name, 17, 4) <> '.zip') or
        (not IsHex(Copy(Name, 1, 16), 16)) or (not IsHex(Hash, 64)) or (Size <= 0) then
        RaiseException(CustomMessage('WebBadIndex'));
      TotalBytes := TotalBytes + Size;
      DownloadPage.Add(UpdateURL + '/' + Archive, Copy(Archive, 8, Length(Archive)), Hash);
    end;

    Summary := FmtMessage(CustomMessage('WebConfirm'), [Lines[0], Megabytes(TotalBytes)]);
    Log(Summary);
    { build_layers uses ZIP_STORED, so archive bytes bound extracted file bytes.
      Keep space for the archives and staging, then recheck after extraction. }
    RequireSpace(TempDir, 2 * TotalBytes + SpaceMargin);
    RequireSpace(DestDrive, TotalBytes + SpaceMargin);
    if not WizardSilent then
      if SuppressibleMsgBox(Summary, mbConfirmation, MB_YESNO, IDNO) <> IDYES then
        RaiseException(CustomMessage('WebCancelled'));

    DownloadPage.Show;
    try
      DownloadPage.Download;
    finally
      DownloadPage.Hide;
    end;
    if not FileExists(TempDir + '\WebSetupLayers.ps1') then
      ExtractTemporaryFile('WebSetupLayers.ps1');
    ProgressPage.SetText(CustomMessage('WebStage'), '');
    ProgressPage.Show;
    try
      RunLayerScript('Stage', CustomMessage('WebStage'));
    finally
      ProgressPage.Hide;
    end;
    RequireSpace(DestDrive, TotalBytes + SpaceMargin);
    TargetVersion := Lines[0];
  except
    Result := FmtMessage(CustomMessage('WebPrepareError'), [GetExceptionMessage]);
  end;
end;

procedure CheckOldManifestRemoved;
begin
  if FileExists(ExpandConstant('{app}\components.json')) then
    RaiseException(CustomMessage('WebOldFiles'));
end;

procedure CheckOldRuntimeRemoved;
begin
  if DirExists(ExpandConstant('{app}\_internal')) then
    RaiseException(CustomMessage('WebOldFiles'));
end;

procedure VerifyInstalledFiles;
begin
  { Inno offers Skip on copy errors. Verify before writing the completion marker. }
  WizardForm.StatusLabel.Caption := CustomMessage('WebVerify');
  RunLayerScript('Verify', CustomMessage('WebVerify'));
end;

procedure VerifyManifestInstalled;
var
  Path: String;
begin
  Path := ExpandConstant('{app}\components.json');
  if not FileExists(Path) then
    RaiseException(CustomMessage('WebManifestFailed'));
  if CompareText(GetSHA256OfFile(Path), ManifestHash) <> 0 then begin
    DeleteFile(Path);
    RaiseException(CustomMessage('WebManifestFailed'));
  end;
end;
