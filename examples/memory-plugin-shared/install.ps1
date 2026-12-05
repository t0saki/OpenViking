# OpenViking context plugin installer for Windows (launcher). Served on both
# documentation hosts, at
# https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1 and
# https://docs.openviking.net/dl/memory-plugin-shared/install.ps1.
#
# In short:
#   - Open source: this script and the installer it runs are built from
#     https://github.com/volcengine/OpenViking (AGPL-3.0) by its GitHub Actions
#     workflows. In the repository: examples/memory-plugin-shared/install.ps1.
#   - It makes sure Node.js 22 or newer is available, downloads the installer
#     (installer.zip) from the documentation site and runs it with Node.js. No
#     administrator rights are needed.
#   - The installer lists every change and asks before making any. With --yes
#     it prints the same list and proceeds.
#
# Run it from PowerShell (Windows PowerShell 5.1 or PowerShell 7):
#   irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1 | iex
# With options:
#   & ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --yes --url <server-url> --api-key <key>
# From cmd, CI or another script, end with `exit $LASTEXITCODE` so the process
# exit code is the installer's (-Command otherwise exits 0 or 1 by whether the
# last statement succeeded):
#   powershell -NoProfile -Command "irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1 | iex; exit $LASTEXITCODE"
# --help lists every option. A plain `irm | iex` run reads the same settings
# from the environment: OPENVIKING_YES=1, OPENVIKING_HARNESS, OPENVIKING_URL,
# OPENVIKING_API_KEY, OPENVIKING_LANG, OPENVIKING_INSTALL_NODE=1.
#
# What this script does:
#   1. Looks for node.exe 22 or newer on PATH and in
#      %LOCALAPPDATA%\OpenViking\node. When there is none it offers to install
#      Node.js LTS: with winget when the session runs as administrator,
#      otherwise from the nodejs.org zip (checked against SHASUMS256.txt) into
#      %LOCALAPPDATA%\OpenViking\node, which is added to the user PATH. Without
#      a terminal, or with --yes, it installs only with --install-node.
#      OPENVIKING_NODE_SOURCE=winget|zip picks the method; OPENVIKING_NODE_DIST
#      names another Node.js download site (default https://nodejs.org/dist).
#   2. Downloads memory-plugin-shared/installer.zip into a new temp directory
#      from https://docs.openviking.net/dl and https://docs.openviking.ai/dl at
#      the same time, keeps the first copy whose marker file names the
#      OpenViking installer, and unpacks it with %SystemRoot%\System32\tar.exe.
#      OPENVIKING_DOWNLOAD_BASE names other locations, separated by spaces.
#   3. Runs `node install.mjs --dist tos` with your arguments (passed as JSON in
#      OPENVIKING_INSTALL_ARGV, so empty values and quotes arrive intact) and
#      the system proxy exported as HTTPS_PROXY when none is set, then deletes
#      the temp directory and leaves the installer's exit code in
#      $LASTEXITCODE (the process exit code when run with -File).
#
# Kept to ASCII and to Windows PowerShell 5.1 syntax: the download hosts serve
# .ps1 without a charset and 5.1 then misreads UTF-8 (the Chinese text below is
# written as \u escapes), and 5.1 has no &&, ||, ?: or ??.

$OpenVikingInstallResult = @(& {
  param($RawArgs)

  Set-StrictMode -Off
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'

  # Windows asks for 22 (install.sh: 18): 20 is end of life, and a fresh install gets the current LTS.
  # Kept equal to VERSION_FLOORS.node.win32 in installer/catalog.mjs.
  $NodeFloor = [version]'22.0.0'
  $DefaultBases = @('https://docs.openviking.net/dl', 'https://docs.openviking.ai/dl')
  $DefaultNodeDist = 'https://nodejs.org/dist'
  # The engine's flags that take a value (installer/catalog.mjs FLAGS): the
  # token after one of these is its value, never a flag of its own.
  $ValueFlags = @('--harness', '--claude-bin', '--claude-bins', '--codex-bin', '--codex-bins', '--dsh-profile',
    '--dist', '--lang', '--source', '--url', '--api-key', '--account', '--user')
  $OvLang = 'en'

  # ---- text ---------------------------------------------------------------

  # The zh side is written with \u escapes to keep this file ASCII.
  function T {
    param([string]$En, [string]$Zh)
    if ($OvLang -eq 'zh') { return [regex]::Unescape($Zh) }
    return $En
  }

  function Write-Info { param([string]$Message) Write-Host "==> $Message" }
  function Write-Warn { param([string]$Message) Write-Host "!!  $Message" }
  # Through the host, as Write-Host is: the console draws it as Unicode (so
  # Chinese shows whatever the code page) and sends it to stderr when that is
  # redirected. [Console]::Error would encode it in the console code page.
  function Write-Err { param([string]$Message) $Host.UI.WriteErrorLine("xx  $Message") }

  # ---- arguments ----------------------------------------------------------

  # PowerShell hands a script its arguments as objects: `--harness a,b` is an
  # array and `--api-key ''` an empty string. Arrays are joined with commas,
  # the way they were typed; everything else becomes its string form.
  function ConvertTo-LauncherArgs {
    param($RawArgs)
    $out = New-Object System.Collections.Generic.List[string]
    if ($null -ne $RawArgs) {
      foreach ($item in @($RawArgs)) {
        if ($null -eq $item) {
          $out.Add('')
        } elseif (($item -is [System.Collections.IEnumerable]) -and -not ($item -is [string])) {
          $parts = New-Object System.Collections.Generic.List[string]
          foreach ($part in $item) { $parts.Add([string]$part) }
          $out.Add(($parts.ToArray() -join ','))
        } else {
          $out.Add([string]$item)
        }
      }
    }
    return ,$out.ToArray()
  }

  # A JSON string literal with everything outside printable ASCII escaped, so
  # the value survives any code page on its way through the environment.
  function ConvertTo-JsonText {
    param([string]$Value)
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    foreach ($ch in $Value.ToCharArray()) {
      $code = [int]$ch
      if ($code -eq 34) {
        [void]$sb.Append('\"')
      } elseif ($code -eq 92) {
        [void]$sb.Append('\\')
      } elseif (($code -lt 32) -or ($code -gt 126)) {
        [void]$sb.Append(('\u{0:x4}' -f $code))
      } else {
        [void]$sb.Append($ch)
      }
    }
    [void]$sb.Append('"')
    return $sb.ToString()
  }

  function ConvertTo-JsonArray {
    param([string[]]$Values)
    $items = New-Object System.Collections.Generic.List[string]
    foreach ($value in @($Values)) { $items.Add((ConvertTo-JsonText $value)) }
    return '[' + ($items.ToArray() -join ',') + ']'
  }

  # One argument quoted for a Windows command line, by the rules the C runtime
  # (and Node.js) parse it with: quotes when empty or holding a space, tab or
  # quote; backslashes doubled only before a quote and at the end.
  function ConvertTo-CommandLineArg {
    param([string]$Value)
    if (($Value.Length -gt 0) -and ($Value -notmatch '[\s"]')) { return $Value }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    foreach ($ch in $Value.ToCharArray()) {
      $code = [int]$ch
      if ($code -eq 92) {
        $backslashes += 1
        continue
      }
      if ($code -eq 34) {
        [void]$sb.Append(('\' * (2 * $backslashes + 1)))
      } elseif ($backslashes -gt 0) {
        [void]$sb.Append(('\' * $backslashes))
      }
      [void]$sb.Append($ch)
      $backslashes = 0
    }
    if ($backslashes -gt 0) { [void]$sb.Append(('\' * (2 * $backslashes))) }
    [void]$sb.Append('"')
    return $sb.ToString()
  }

  # `0` turns an OPENVIKING_YES-style switch off, as the engine reads it (installer/args.mjs).
  function Test-EnvSwitch {
    param([string]$Value)
    return (-not [string]::IsNullOrEmpty($Value)) -and ($Value -ne '0')
  }

  # What the launcher itself needs from the arguments; the engine parses them
  # again in full. Walks them the way the engine does, so `--api-key -y`
  # passes "-y" as the key and is not --yes.
  function Get-LauncherOptions {
    param([string[]]$ArgList, [string]$EnvYes, [string]$EnvInstallNode)
    $options = @{ Lang = ''; Yes = (Test-EnvSwitch $EnvYes); InstallNode = (Test-EnvSwitch $EnvInstallNode); Help = $false }
    $list = @($ArgList)
    for ($i = 0; $i -lt $list.Count; $i++) {
      $token = $list[$i]
      if ($ValueFlags -ccontains $token) {
        $value = ''
        if ($i + 1 -lt $list.Count) { $value = $list[$i + 1] }
        $i++
        if ($token -ceq '--lang') { $options.Lang = $value }
        continue
      }
      if (($token -ceq '--yes') -or ($token -ceq '-y')) { $options.Yes = $true }
      elseif ($token -ceq '--install-node') { $options.InstallNode = $true }
      elseif (($token -ceq '--help') -or ($token -ceq '-h')) { $options.Help = $true }
    }
    return $options
  }

  # --lang, then OPENVIKING_LANG, then the Windows display language.
  function Resolve-LauncherLang {
    param([string]$ArgLang, [string]$EnvLang, [string]$UiCulture)
    foreach ($value in @($ArgLang, $EnvLang)) {
      if (-not [string]::IsNullOrEmpty($value)) {
        if ($value -cmatch '^zh') { return 'zh' }
        return 'en'
      }
    }
    if ($UiCulture -like 'zh*') { return 'zh' }
    return 'en'
  }

  # ---- native commands ------------------------------------------------------

  # Every native program runs through here. A Process with no redirection
  # shares this console, so node sees a real terminal for its arrow-key menus;
  # the command line is quoted here rather than by PowerShell, whose 5.1
  # quoting drops empty arguments and strips embedded quotes.
  function Invoke-Native {
    param([string]$FilePath, [string[]]$ArgumentList = @(), [switch]$Capture, [string]$WorkingDirectory = '')
    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
      $quoted = New-Object System.Collections.Generic.List[string]
      foreach ($arg in @($ArgumentList)) { $quoted.Add((ConvertTo-CommandLineArg $arg)) }
      $psi = New-Object System.Diagnostics.ProcessStartInfo
      $psi.FileName = $FilePath
      $psi.Arguments = ($quoted.ToArray() -join ' ')
      $psi.UseShellExecute = $false
      if ($WorkingDirectory) { $psi.WorkingDirectory = $WorkingDirectory }
      if ($Capture) {
        $psi.RedirectStandardOutput = $true
        $psi.StandardOutputEncoding = New-Object System.Text.UTF8Encoding $false
      }
      $process = [System.Diagnostics.Process]::Start($psi)
      $output = ''
      if ($Capture) { $output = $process.StandardOutput.ReadToEnd() }
      $process.WaitForExit()
      return @{ Code = $process.ExitCode; Output = $output; Error = '' }
    } catch {
      return @{ Code = -1; Output = ''; Error = $_.Exception.Message }
    } finally {
      $ErrorActionPreference = $savedPreference
    }
  }

  # bsdtar by full path: a Git for Windows tar.exe earlier on PATH is GNU tar,
  # which cannot read zip files. A 32-bit PowerShell on 64-bit Windows sees
  # the real System32 as Sysnative.
  function Get-SystemTar {
    $root = $env:SystemRoot
    if ([string]::IsNullOrEmpty($root)) { $root = 'C:\Windows' }
    if ([Environment]::Is64BitOperatingSystem -and -not [Environment]::Is64BitProcess) {
      $sysnative = [IO.Path]::Combine($root, 'Sysnative', 'tar.exe')
      if (Test-Path -LiteralPath $sysnative -PathType Leaf) { return $sysnative }
    }
    $tar = [IO.Path]::Combine($root, 'System32', 'tar.exe')
    if (Test-Path -LiteralPath $tar -PathType Leaf) { return $tar }
    return $null
  }

  function Expand-ZipFile {
    param([string]$Zip, [string]$Destination)
    [void](New-Item -ItemType Directory -Force -Path $Destination)
    $tar = Get-SystemTar
    if ($tar) {
      # tar.exe reads its arguments in the ANSI code page, which turns a user
      # name in Chinese into '??'. So it is given no path: it runs in the
      # destination, on a copy of the zip under an ASCII name.
      $local = [IO.Path]::Combine($Destination, '.openviking-archive.zip')
      try {
        Copy-Item -LiteralPath $Zip -Destination $local -Force
        $result = Invoke-Native $tar @('-xf', '.openviking-archive.zip') -WorkingDirectory $Destination
        return $result.Code -eq 0
      } finally {
        Remove-Item -LiteralPath $local -Force -ErrorAction SilentlyContinue
      }
    }
    # Windows before 10 1803 has no tar.exe; Expand-Archive is slow but works.
    try {
      Expand-Archive -LiteralPath $Zip -DestinationPath $Destination -Force
      return $true
    } catch {
      return $false
    }
  }

  function Remove-TreeQuietly {
    param([string]$Path)
    if ([string]::IsNullOrEmpty($Path) -or -not (Test-Path -LiteralPath $Path)) { return }
    try {
      Remove-Item -LiteralPath $Path -Recurse -Force
    } catch {
      # A virus scanner can hold a file just written for a moment.
      Start-Sleep -Seconds 1
      try { Remove-Item -LiteralPath $Path -Recurse -Force } catch { }
    }
  }

  function New-WebClient {
    $client = New-Object System.Net.WebClient
    $client.Headers['User-Agent'] = 'openviking-install-ps1'
    $client.Encoding = [System.Text.Encoding]::UTF8
    return $client
  }

  # ---- Node.js --------------------------------------------------------------

  function Get-NodeVersion {
    param([string]$Node)
    $result = Invoke-Native $Node @('--version') -Capture
    if ($result.Code -ne 0) { return $null }
    $text = ([string]$result.Output).Trim()
    if ($text -match '^v(\d+\.\d+\.\d+)') { return [version]$Matches[1] }
    return $null
  }

  function Get-LocalAppData {
    if (-not [string]::IsNullOrEmpty($env:LOCALAPPDATA)) { return $env:LOCALAPPDATA }
    return [Environment]::GetFolderPath('LocalApplicationData')
  }

  function Get-PrivateNodeDir {
    return [IO.Path]::Combine((Get-LocalAppData), 'OpenViking', 'node')
  }

  # The first node.exe new enough: on PATH first, then the copy this script
  # installs. Returns @{ Path; Version; Found } where Found is the newest too-old one.
  function Find-Node {
    $candidates = New-Object System.Collections.Generic.List[string]
    foreach ($command in @(Get-Command node.exe -CommandType Application -All -ErrorAction SilentlyContinue)) {
      if ($command.Path) { $candidates.Add($command.Path) }
    }
    $candidates.Add([IO.Path]::Combine((Get-PrivateNodeDir), 'node.exe'))
    $found = $null
    foreach ($candidate in $candidates) {
      if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
      $version = Get-NodeVersion $candidate
      if ($null -eq $version) { continue }
      if ($version -ge $NodeFloor) { return @{ Path = $candidate; Version = $version; Found = $found } }
      if (($null -eq $found) -or ($version -gt $found)) { $found = $version }
    }
    return @{ Path = $null; Version = $null; Found = $found }
  }

  # Node's arch, read from the registry, which sees through x64 emulation on
  # ARM64.
  function Get-NodeArch {
    $arch = $null
    try {
      $arch = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').PROCESSOR_ARCHITECTURE
    } catch { }
    if ([string]::IsNullOrEmpty($arch)) { $arch = $env:PROCESSOR_ARCHITEW6432 }
    if ([string]::IsNullOrEmpty($arch)) { $arch = $env:PROCESSOR_ARCHITECTURE }
    if ($arch -eq 'AMD64') { return 'x64' }
    if ($arch -eq 'ARM64') { return 'arm64' }
    return $null
  }

  function Test-Elevated {
    try {
      $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
      return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    } catch {
      return $false
    }
  }

  function Add-SessionPath {
    param([string]$Dir)
    $entries = @($env:Path -split ';' | Where-Object { $_ -ne '' })
    foreach ($entry in $entries) {
      if ($entry.TrimEnd('\') -ieq $Dir.TrimEnd('\')) { return }
    }
    $env:Path = (@($Dir) + $entries) -join ';'
  }

  # Prepend to the user PATH in HKCU, keeping the unexpanded value and its
  # REG_EXPAND_SZ type, then tell running programs it changed.
  function Add-UserPath {
    param([string]$Dir)
    $key = 'registry::HKEY_CURRENT_USER\Environment'
    $current = [string]((Get-Item -LiteralPath $key).GetValue('Path', '', 'DoNotExpandEnvironmentNames'))
    $entries = @($current -split ';' | Where-Object { $_ -ne '' })
    foreach ($entry in $entries) {
      if ([Environment]::ExpandEnvironmentVariables($entry).TrimEnd('\') -ieq $Dir.TrimEnd('\')) { return }
    }
    Set-ItemProperty -Type ExpandString -LiteralPath $key -Name Path -Value ((@($Dir) + $entries) -join ';')
    # Setting any user variable broadcasts WM_SETTINGCHANGE.
    $dummy = 'openviking-' + [guid]::NewGuid().ToString('N')
    [Environment]::SetEnvironmentVariable($dummy, '1', 'User')
    [Environment]::SetEnvironmentVariable($dummy, [NullString]::Value, 'User')
  }

  # SHA-256 through .NET: Get-FileHash lives in a module that Windows
  # PowerShell started from PowerShell 7 can fail to load (PSModulePath then
  # names 7's modules first).
  function Get-Sha256Hex {
    param([string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
      $bytes = $sha.ComputeHash($stream)
    } finally {
      $stream.Dispose()
      $sha.Dispose()
    }
    return ([BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
  }

  # The version of the newest LTS release in <dist>/index.json that has a zip
  # for this arch, or $null. 5.1's ConvertFrom-Json emits a top-level array as
  # one object, so the call is parenthesised for @() to enumerate it.
  function Select-NodeRelease {
    param([string]$IndexJson, [string]$Arch)
    $entries = @((ConvertFrom-Json -InputObject $IndexJson))
    foreach ($entry in $entries) {
      if ($entry.lts -and (@($entry.files) -contains "win-$Arch-zip") -and ([string]$entry.version -match '^v\d+\.\d+\.\d+$')) {
        return [string]$entry.version
      }
    }
    return $null
  }

  # The newest LTS zip for this arch from <dist>/index.json, verified against
  # the release's SHASUMS256.txt, unpacked next to its final place and then
  # moved there. Returns the path of node.exe.
  function Install-NodeZip {
    param([string]$DistBase, [string]$WorkDir)
    $arch = Get-NodeArch
    if ($null -eq $arch) {
      throw (T 'Node.js offers no download for this processor; install Node.js 22 or newer from https://nodejs.org and run this command again.' '\u8fd9\u79cd\u5904\u7406\u5668\u6ca1\u6709\u53ef\u4e0b\u8f7d\u7684 Node.js\uff0c\u8bf7\u4ece https://nodejs.org \u5b89\u88c5 Node.js 22 \u6216\u66f4\u9ad8\u7248\u672c\u540e\u91cd\u65b0\u8fd0\u884c\u672c\u547d\u4ee4\u3002')
    }
    $base = $DistBase.TrimEnd('/')
    $client = New-WebClient
    try {
      $version = Select-NodeRelease ($client.DownloadString("$base/index.json")) $arch
      if ($null -eq $version) { throw "$base/index.json lists no LTS release for win-$arch." }
      $name = "node-$version-win-$arch"
      Write-Info ((T 'Downloading Node.js {0} ({1}) from {2}...' '\u6b63\u5728\u4ece {2} \u4e0b\u8f7d Node.js {0}\uff08{1}\uff09...') -f $version, $arch, $base)
      $sums = [IO.Path]::Combine($WorkDir, 'SHASUMS256.txt')
      $zip = [IO.Path]::Combine($WorkDir, "$name.zip")
      $client.DownloadFile("$base/$version/SHASUMS256.txt", $sums)
      $client.DownloadFile("$base/$version/$name.zip", $zip)
    } finally {
      $client.Dispose()
    }

    $expected = $null
    foreach ($line in (Get-Content -LiteralPath $sums)) {
      if ($line -match '^([0-9a-fA-F]{64})\s+(\S+)$' -and $Matches[2] -eq "$name.zip") { $expected = $Matches[1].ToLowerInvariant() }
    }
    $actual = Get-Sha256Hex $zip
    if ($expected -ne $actual) {
      throw (T 'The Node.js download does not match its published SHA-256 checksum, so it was not installed.' '\u4e0b\u8f7d\u7684 Node.js \u4e0e\u5b98\u65b9\u516c\u5e03\u7684 SHA-256 \u6821\u9a8c\u503c\u4e0d\u4e00\u81f4\uff0c\u6ca1\u6709\u5b89\u88c5\u3002')
    }

    # Unpack on the destination's volume: Move-Item cannot move a directory to another volume.
    $destination = Get-PrivateNodeDir
    $parent = [IO.Path]::GetDirectoryName($destination)
    [void](New-Item -ItemType Directory -Force -Path $parent)
    $suffix = [guid]::NewGuid().ToString('N')
    $unpack = [IO.Path]::Combine($parent, ".node-unpack-$suffix")
    $old = $null
    try {
      if (-not (Expand-ZipFile $zip $unpack)) { throw "Could not unpack $zip." }
      $unpacked = [IO.Path]::Combine($unpack, $name)
      if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($unpacked, 'node.exe')) -PathType Leaf)) { throw "$name.zip holds no $name\node.exe." }
      if (Test-Path -LiteralPath $destination) {
        $old = "$destination.old-$suffix"
        [IO.Directory]::Move($destination, $old)
      }
      [IO.Directory]::Move($unpacked, $destination)
    } finally {
      Remove-TreeQuietly $unpack
      if ($old) { Remove-TreeQuietly $old }
    }
    Add-UserPath $destination
    Add-SessionPath $destination
    Write-Info ((T 'Node.js {0} is installed in {1} and on your PATH.' 'Node.js {0} \u5df2\u5b89\u88c5\u5230 {1}\uff0c\u5e76\u5df2\u52a0\u5165 PATH\u3002') -f $version, $destination)
    return [IO.Path]::Combine($destination, 'node.exe')
  }

  # Where the Node.js MSI installs. winget installs the OS's architecture, but
  # a 32-bit PowerShell on 64-bit Windows has ProgramFiles set to the (x86)
  # folder; ProgramW6432 names the native one there and is unset on 32-bit Windows.
  function Get-ProgramFilesNodeDir {
    $programFiles = $env:ProgramW6432
    if ([string]::IsNullOrEmpty($programFiles)) { $programFiles = $env:ProgramFiles }
    if ([string]::IsNullOrEmpty($programFiles)) { $programFiles = 'C:\Program Files' }
    return [IO.Path]::Combine($programFiles, 'nodejs')
  }

  # winget installs Node.js for all users, which needs the elevated session it
  # is used from. Returns the path of node.exe, or $null to fall back to the zip.
  function Install-NodeWinget {
    $winget = @(Get-Command winget.exe -CommandType Application -ErrorAction SilentlyContinue) | Select-Object -First 1
    if ($null -eq $winget) { return $null }
    Write-Info (T 'Installing Node.js LTS with winget...' '\u6b63\u5728\u7528 winget \u5b89\u88c5 Node.js LTS...')
    $result = Invoke-Native $winget.Path @('install', '--id', 'OpenJS.NodeJS.LTS', '--exact', '--source', 'winget',
      '--silent', '--accept-source-agreements', '--accept-package-agreements')
    $dir = Get-ProgramFilesNodeDir
    $node = [IO.Path]::Combine($dir, 'node.exe')
    if (($result.Code -eq 0) -and (Test-Path -LiteralPath $node -PathType Leaf)) {
      Add-SessionPath $dir
      # The MSI also appends npm's global bin directory to the user PATH,
      # which this session does not see: the installer looks for `ov` there.
      if (-not [string]::IsNullOrEmpty($env:APPDATA)) {
        $npmBin = [IO.Path]::Combine($env:APPDATA, 'npm')
        $present = $false
        foreach ($entry in @($env:Path -split ';')) {
          if ($entry.TrimEnd('\') -ieq $npmBin) { $present = $true }
        }
        if (-not $present) { $env:Path = $env:Path.TrimEnd(';') + ';' + $npmBin }
      }
      return $node
    }
    Write-Warn ((T 'winget did not finish (exit code {0}); installing Node.js from the nodejs.org zip instead.' 'winget \u672a\u5b8c\u6210\uff08\u9000\u51fa\u7801 {0}\uff09\uff0c\u6539\u4e3a\u7528 nodejs.org \u7684 zip \u5b89\u88c5 Node.js\u3002') -f $result.Code)
    return $null
  }

  function Write-NodeHelp {
    Write-Host (T 'Two ways to get Node.js:' '\u83b7\u53d6 Node.js \u6709\u4e24\u79cd\u65b9\u5f0f\uff1a')
    Write-Host (T '  1. Run: winget install OpenJS.NodeJS.LTS, then open a new PowerShell window and run this command again.' '  1. \u8fd0\u884c winget install OpenJS.NodeJS.LTS\uff0c\u7136\u540e\u6253\u5f00\u65b0\u7684 PowerShell \u7a97\u53e3\u91cd\u65b0\u8fd0\u884c\u672c\u547d\u4ee4\u3002')
    Write-Host ((T '  2. To install Node.js for your user in {0}, run  $env:OPENVIKING_INSTALL_NODE = ''1''  and then this command again (when you pass options, add --install-node instead).' '  2. \u5982\u9700\u4e3a\u5f53\u524d\u7528\u6237\u628a Node.js \u5b89\u88c5\u5230 {0}\uff0c\u5148\u8fd0\u884c  $env:OPENVIKING_INSTALL_NODE = ''1''  \u518d\u91cd\u65b0\u8fd0\u884c\u672c\u547d\u4ee4\uff08\u5e26\u9009\u9879\u8fd0\u884c\u65f6\uff0c\u6539\u4e3a\u52a0\u4e0a --install-node\uff09\u3002') -f (Get-PrivateNodeDir))
  }

  # A prompt needs a console on stdin, and Read-Host fails under -NonInteractive.
  function Test-InteractiveConsole {
    if (-not [Environment]::UserInteractive) { return $false }
    foreach ($arg in [Environment]::GetCommandLineArgs()) {
      if ($arg -match '^-noni') { return $false }
    }
    try { return -not [Console]::IsInputRedirected } catch { return $false }
  }

  # Returns @{ Path; Source } with Source 'winget' or 'zip' when this run
  # installed Node.js, @{ Help } when --help was answered without Node.js, or
  # $null when there is no usable Node.js.
  function Initialize-Node {
    param($Options, [string]$WorkDir)
    $node = Find-Node
    if ($node.Path) { return @{ Path = $node.Path; Source = '' } }
    if ($node.Found) {
      Write-Err ((T 'OpenViking needs Node.js 22 or newer; this computer has {0}.' 'OpenViking \u9700\u8981 Node.js 22 \u6216\u66f4\u9ad8\u7248\u672c\uff0c\u8fd9\u53f0\u7535\u8111\u4e0a\u662f {0}\u3002') -f $node.Found)
    } else {
      Write-Err (T 'OpenViking needs Node.js 22 or newer.' 'OpenViking \u9700\u8981 Node.js 22 \u6216\u66f4\u9ad8\u7248\u672c\u3002')
    }
    # install.sh prints its usage before it looks for Node.js (install.sh:314);
    # here the usage comes from the engine, so --help without Node.js says
    # where it is and offers no install unless --install-node asks for one.
    if ($Options.Help -and -not $Options.InstallNode) {
      Write-Host (T 'The full option list comes from the installer, which runs on Node.js 22 or newer. Settings also read from the environment: OPENVIKING_YES, OPENVIKING_HARNESS, OPENVIKING_URL, OPENVIKING_API_KEY, OPENVIKING_LANG, OPENVIKING_INSTALL_NODE.' '\u5b8c\u6574\u7684\u9009\u9879\u5217\u8868\u7531\u5b89\u88c5\u811a\u672c\u7ed9\u51fa\uff0c\u5b83\u5728 Node.js 22 \u6216\u66f4\u9ad8\u7248\u672c\u4e0a\u8fd0\u884c\u3002\u4ee5\u4e0b\u8bbe\u7f6e\u4e5f\u53ef\u4ee5\u4ece\u73af\u5883\u53d8\u91cf\u8bfb\u53d6\uff1aOPENVIKING_YES\u3001OPENVIKING_HARNESS\u3001OPENVIKING_URL\u3001OPENVIKING_API_KEY\u3001OPENVIKING_LANG\u3001OPENVIKING_INSTALL_NODE\u3002')
      Write-NodeHelp
      return @{ Help = $true }
    }
    $install = $Options.InstallNode
    if ((-not $install) -and (-not $Options.Yes) -and (Test-InteractiveConsole)) {
      $answer = Read-Host (T 'Install Node.js LTS now? [Y/n]' '\u73b0\u5728\u5b89\u88c5 Node.js LTS \u5417\uff1f[Y/n]')
      $install = -not ($answer -match '^\s*(n|no)\s*$')
    }
    if (-not $install) {
      Write-NodeHelp
      return $null
    }
    $source = $env:OPENVIKING_NODE_SOURCE
    if (($source -ne 'winget') -and ($source -ne 'zip')) {
      $source = 'zip'
      if (Test-Elevated) { $source = 'winget' }
    }
    $path = $null
    if ($source -eq 'winget') { $path = Install-NodeWinget }
    if ($null -eq $path) {
      $source = 'zip'
      $dist = $env:OPENVIKING_NODE_DIST
      if ([string]::IsNullOrEmpty($dist)) { $dist = $DefaultNodeDist }
      $path = Install-NodeZip $dist $WorkDir
    }
    $version = Get-NodeVersion $path
    if (($null -eq $version) -or ($version -lt $NodeFloor)) {
      throw ((T 'Node.js was installed, but {0} does not run as Node.js 22 or newer; open a new PowerShell window and run this command again.' 'Node.js \u5df2\u5b89\u88c5\uff0c\u4f46 {0} \u672a\u80fd\u4f5c\u4e3a Node.js 22 \u6216\u66f4\u9ad8\u7248\u672c\u8fd0\u884c\uff1b\u8bf7\u6253\u5f00\u65b0\u7684 PowerShell \u7a97\u53e3\u91cd\u65b0\u8fd0\u884c\u672c\u547d\u4ee4\u3002') -f $path)
    }
    return @{ Path = $path; Source = $source }
  }

  # ---- the installer engine -------------------------------------------------

  function Get-DownloadBases {
    $raw = $env:OPENVIKING_DOWNLOAD_BASE
    # OPENVIKING_TOS_BASE is the name earlier installers read (bootstrap.sh).
    if ([string]::IsNullOrEmpty($raw)) { $raw = $env:OPENVIKING_TOS_BASE }
    if ([string]::IsNullOrEmpty($raw)) { return $DefaultBases }
    return @($raw -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.TrimEnd('/') })
  }

  # The engine root inside an unpacked installer.zip, or $null when the marker
  # does not name the OpenViking installer (layout.mjs markerContent).
  function Test-EngineDir {
    param([string]$Dir)
    $root = [IO.Path]::Combine($Dir, 'openviking-installer')
    $marker = [IO.Path]::Combine($root, '.openviking-installer')
    $entry = [IO.Path]::Combine($root, 'memory-plugin-shared', 'installer', 'install.mjs')
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) { return $null }
    try {
      $data = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($marker))
    } catch {
      return $null
    }
    if ($data.name -ne 'openviking-installer') { return $null }
    if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) { return $null }
    return $entry
  }

  # Ask every base at once and keep the first answer that holds the installer,
  # as bootstrap.sh does. WebClient uses the system proxy. Returns
  # @{ Base; Entry } or $null.
  function Get-Engine {
    param([string[]]$Bases, [string]$WorkDir)
    $pending = New-Object System.Collections.ArrayList
    $errors = New-Object System.Collections.Generic.List[string]
    $n = 0
    foreach ($base in $Bases) {
      $n++
      $url = "$base/memory-plugin-shared/installer.zip"
      $file = [IO.Path]::Combine($WorkDir, "$n.zip")
      try {
        $client = New-WebClient
        $task = $client.DownloadFileTaskAsync([Uri]$url, $file)
        [void]$pending.Add(@{ Base = $base; Url = $url; File = $file; Dir = [IO.Path]::Combine($WorkDir, "$n"); Client = $client; Task = $task })
      } catch {
        $errors.Add("${url}: $($_.Exception.Message)")
      }
    }
    $deadline = (Get-Date).AddSeconds(120)
    $chosen = $null
    try {
      while (($pending.Count -gt 0) -and ($null -eq $chosen) -and ((Get-Date) -lt $deadline)) {
        $tasks = [System.Threading.Tasks.Task[]]@($pending | ForEach-Object { $_.Task })
        # Short waits keep Ctrl+C responsive.
        $index = [System.Threading.Tasks.Task]::WaitAny($tasks, 200)
        if ($index -lt 0) { continue }
        $item = $pending[$index]
        $pending.RemoveAt($index)
        $item.Client.Dispose()
        if ($item.Task.Status -ne 'RanToCompletion') {
          $reason = 'failed'
          if ($item.Task.Exception) { $reason = $item.Task.Exception.GetBaseException().Message }
          $errors.Add("$($item.Url): $reason")
          continue
        }
        $entry = $null
        if (Expand-ZipFile $item.File $item.Dir) { $entry = Test-EngineDir $item.Dir }
        if ($entry) {
          $chosen = @{ Base = $item.Base; Entry = $entry }
        } else {
          Write-Err ((T '{0} is not the OpenViking installer.' '{0} \u4e0d\u662f OpenViking \u5b89\u88c5\u811a\u672c\u3002') -f $item.Url)
        }
      }
    } finally {
      foreach ($item in $pending) {
        try { $item.Client.CancelAsync() } catch { }
        try { $item.Client.Dispose() } catch { }
        $errors.Add("$($item.Url): timed out")
      }
    }
    if ($chosen) { return $chosen }
    foreach ($line in $errors) { Write-Err $line }
    Write-Err ((T 'Could not download the installer from: {0}' '\u65e0\u6cd5\u4ece\u4ee5\u4e0b\u5730\u5740\u4e0b\u8f7d\u5b89\u88c5\u811a\u672c\uff1a{0}') -f ($Bases -join ' '))
    return $null
  }

  # The user's proxy bypass list (Internet Options > LAN settings > Advanced),
  # or '' when there is none.
  function Get-ProxyOverride {
    try {
      $key = 'registry::HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
      return [string]((Get-Item -LiteralPath $key).GetValue('ProxyOverride', ''))
    } catch {
      return ''
    }
  }

  # The bypass list as NO_PROXY, after the local addresses: `*.corp.example`
  # becomes `.corp.example`, a plain host stays. `<local>` (dotless names) and
  # other wildcards such as `10.*` have no NO_PROXY form and are left out.
  function ConvertTo-NoProxy {
    param([string]$Override)
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($entry in @('localhost', '127.0.0.1', '::1') + @($Override -split '[;\s]+')) {
      $value = $entry.Trim()
      if ($value.StartsWith('*.')) { $value = $value.Substring(1) }
      if (($value -eq '') -or ($value -eq '<local>') -or $value.Contains('*')) { continue }
      if (-not $out.Contains($value)) { $out.Add($value) }
    }
    return ($out.ToArray() -join ',')
  }

  # Node's fetch does not read the Windows proxy settings, so the system proxy
  # for the download site is handed over as HTTPS_PROXY/HTTP_PROXY when the
  # user set none, with NODE_USE_ENV_PROXY=1 to make fetch use it
  # (https://nodejs.org/api/cli.html#node_use_env_proxy1; installer/http.mjs
  # falls back to curl.exe on a Node without it). Local addresses and the
  # user's bypass list skip the proxy, so a server on this computer or on the
  # intranet is reached the way Windows reaches it.
  function Get-ProxyEnv {
    param([string]$Base)
    $set = @{}
    $have = $false
    foreach ($name in @('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy')) {
      if (-not [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable($name))) { $have = $true }
    }
    if (-not $have) {
      try {
        $uri = [Uri]$Base
        $proxy = [System.Net.WebRequest]::GetSystemWebProxy().GetProxy($uri)
        if ($proxy -and ($proxy.Authority -ne $uri.Authority)) {
          $value = "$($proxy.Scheme)://$($proxy.Authority)"
          $set['HTTPS_PROXY'] = $value
          $set['HTTP_PROXY'] = $value
          if ([string]::IsNullOrEmpty($env:NO_PROXY) -and [string]::IsNullOrEmpty($env:no_proxy)) {
            $set['NO_PROXY'] = ConvertTo-NoProxy (Get-ProxyOverride)
          }
          $have = $true
        }
      } catch { }
    }
    if ($have -and [string]::IsNullOrEmpty($env:NODE_USE_ENV_PROXY)) { $set['NODE_USE_ENV_PROXY'] = '1' }
    return $set
  }

  # $null removes a variable. PowerShell turns a plain $null into "" for a
  # string parameter, which .NET Core then sets rather than removes.
  function Set-ProcessEnv {
    param([string]$Name, $Value)
    if ($null -eq $Value) { $Value = [NullString]::Value }
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
  }

  # Run the engine with these variables set for it only: under `irm | iex`
  # this is the user's own session, which keeps its environment afterwards.
  function Invoke-Engine {
    param([string]$Node, [string]$Entry, [hashtable]$Environment)
    $saved = @{}
    foreach ($name in @($Environment.Keys)) {
      $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
      Set-ProcessEnv $name $Environment[$name]
    }
    try {
      $result = Invoke-Native $Node @($Entry, '--dist', 'tos')
      if ($result.Error) { Write-Err "${Node}: $($result.Error)" }
      return $result.Code
    } finally {
      foreach ($name in @($saved.Keys)) { Set-ProcessEnv $name $saved[$name] }
    }
  }

  # ---- main -----------------------------------------------------------------

  function Invoke-Main {
    param([string[]]$ArgList, $Options)
    $psVersion = $PSVersionTable.PSVersion
    if (($psVersion.Major -lt 5) -or (($psVersion.Major -eq 5) -and ($psVersion.Minor -lt 1))) {
      Write-Err ((T 'OpenViking needs Windows PowerShell 5.1 or PowerShell 7; this is PowerShell {0}.' 'OpenViking \u9700\u8981 Windows PowerShell 5.1 \u6216 PowerShell 7\uff0c\u5f53\u524d\u662f PowerShell {0}\u3002') -f $psVersion)
      return 1
    }
    # Windows PowerShell 5.1 may not offer TLS 1.2 by default.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $workDir = [IO.Path]::Combine([IO.Path]::GetTempPath(), 'openviking-install-' + [guid]::NewGuid().ToString('N'))
    [void](New-Item -ItemType Directory -Force -Path $workDir)
    try {
      $node = $null
      try {
        $node = Initialize-Node $Options $workDir
      } catch {
        Write-Err ((T 'Could not install Node.js: {0}' '\u65e0\u6cd5\u5b89\u88c5 Node.js\uff1a{0}') -f $_.Exception.Message)
        Write-NodeHelp
        return 1
      }
      if ($null -eq $node) { return 1 }
      if ($node.Help) { return 0 }

      $bases = @(Get-DownloadBases)
      Write-Info (T 'Downloading the OpenViking installer...' '\u6b63\u5728\u4e0b\u8f7d OpenViking \u5b89\u88c5\u811a\u672c...')
      $engine = Get-Engine $bases $workDir
      if ($null -eq $engine) { return 1 }

      $environment = Get-ProxyEnv $engine.Base
      $environment['OPENVIKING_INSTALL_ARGV'] = ConvertTo-JsonArray $ArgList
      $environment['OPENVIKING_DOWNLOAD_BASE'] = $engine.Base
      $environment['OPENVIKING_INSTALLER_REEXEC'] = '0'
      # The language this launcher chose from the display language, so the
      # engine's default matches it (installer/i18n.mjs).
      $environment['OPENVIKING_LANG_DETECTED'] = $OvLang
      # Set only when this run installed Node.js, so the engine can say that
      # agents already open need a restart to find it.
      $environment['OPENVIKING_NODE_SOURCE'] = $null
      if ($node.Source) { $environment['OPENVIKING_NODE_SOURCE'] = $node.Source }
      # The engine writes hook commands for the node.exe it finds first on
      # PATH, so the one checked above goes first even when an older one came
      # before it (machine PATH entries precede the user's).
      $environment['PATH'] = [IO.Path]::GetDirectoryName($node.Path) + [IO.Path]::PathSeparator + $env:PATH
      # A restarted agent gets the machine PATH, then the user's: the engine
      # warns when the node first there is too old for the hooks.
      $environment['OPENVIKING_AGENT_PATH'] = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
      return (Invoke-Engine $node.Path $engine.Entry $environment)
    } finally {
      Remove-TreeQuietly $workDir
    }
  }

  try {
    $argList = ConvertTo-LauncherArgs $RawArgs
    $options = Get-LauncherOptions $argList $env:OPENVIKING_YES $env:OPENVIKING_INSTALL_NODE
    $culture = ''
    try { $culture = [System.Globalization.CultureInfo]::CurrentUICulture.Name } catch { }
    # Read by T from this scope.
    $OvLang = Resolve-LauncherLang $options.Lang $env:OPENVIKING_LANG $culture
    return [int](Invoke-Main $argList $options)
  } catch {
    Write-Err $_.Exception.Message
    return 1
  }
} $args)

# Hand back the installer's exit code. `exit` would close the window of an
# `irm | iex` run, so it is used only when this text was read from a file
# (-File, & .\install.ps1): a script block parsed from a file knows that file,
# one parsed from a string (iex, [scriptblock]::Create) does not. Otherwise
# the code is left in $LASTEXITCODE.
$OpenVikingInstallCode = 1
if ($OpenVikingInstallResult.Count -gt 0) { $OpenVikingInstallCode = $OpenVikingInstallResult[-1] -as [int] }
if ($null -eq $OpenVikingInstallCode) { $OpenVikingInstallCode = 1 }
Remove-Variable -Name OpenVikingInstallResult -ErrorAction SilentlyContinue
if (({ }).File) { exit $OpenVikingInstallCode }
$global:LASTEXITCODE = $OpenVikingInstallCode
Remove-Variable -Name OpenVikingInstallCode -ErrorAction SilentlyContinue
return
