#Requires -Version 5.1

[CmdletBinding()]
param(
    [switch]$PreflightOnly,
    [ValidateRange(5, 120)]
    [int]$OllamaWaitSeconds = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$VenvRoot = Join-Path $RepoRoot ".venv-tts"
$PythonExe = Join-Path $VenvRoot "Scripts\python.exe"
$BotExe = Join-Path $VenvRoot "Scripts\discordtalk-discord.exe"
$BotModule = Join-Path $RepoRoot "apps\discord_bot\main.py"
$EnvironmentFile = Join-Path $RepoRoot ".env"
$AssistantConfigFile = Join-Path $RepoRoot "config\assistant.json"
$OllamaApiRoot = "http://127.0.0.1:11434"
$LocalAppData = [Environment]::GetFolderPath("LocalApplicationData")
$StateDirectory = Join-Path $LocalAppData "DiscordTalk"

function Write-StartupStatus {
    param(
        [Parameter(Mandatory = $true)]
        [ValidateSet("INFO", "OK", "WARN", "ERROR")]
        [string]$Kind,
        [Parameter(Mandatory = $true)]
        [string]$Message
    )

    $color = switch ($Kind) {
        "OK" { "Green" }
        "WARN" { "Yellow" }
        "ERROR" { "Red" }
        default { "Cyan" }
    }
    Write-Host ("[{0}] {1}" -f $Kind, $Message) -ForegroundColor $color
}

function Get-LauncherStatePath {
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        $pathBytes = [Text.Encoding]::UTF8.GetBytes($RepoRoot.ToLowerInvariant())
        $hashBytes = $hasher.ComputeHash($pathBytes)
        $pathHash = ([BitConverter]::ToString($hashBytes)).Replace("-", "").Substring(0, 12)
    }
    finally {
        $hasher.Dispose()
    }
    return Join-Path $StateDirectory ("launcher-state-{0}.json" -f $pathHash)
}

$StatePath = Get-LauncherStatePath

function New-LauncherState {
    return [ordered]@{
        SchemaVersion = 1
        Repository = $RepoRoot
        BotPid = $null
        BotStartedAtUtc = $null
        BotExecutable = $null
        OllamaStartedByLauncher = $false
        OllamaLauncherPid = $null
        OllamaLauncherStartedAtUtc = $null
        StopRequested = $false
    }
}

function Read-LauncherState {
    $state = New-LauncherState
    if (-not (Test-Path -LiteralPath $StatePath -PathType Leaf)) {
        return $state
    }

    try {
        $saved = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
        foreach ($key in @($state.Keys)) {
            $property = $saved.PSObject.Properties[$key]
            if ($null -ne $property) {
                $state[$key] = $property.Value
            }
        }
    }
    catch {
        Write-StartupStatus "WARN" "Ignoring an unreadable stale launcher state file."
    }
    return $state
}

function Save-LauncherState {
    param([Parameter(Mandatory = $true)][System.Collections.IDictionary]$State)

    if (-not (Test-Path -LiteralPath $StateDirectory -PathType Container)) {
        New-Item -ItemType Directory -Path $StateDirectory -Force | Out-Null
    }
    $State | ConvertTo-Json | Set-Content -LiteralPath $StatePath -Encoding UTF8
}

function Test-OwnedProcess {
    param(
        [object]$ProcessId,
        [object]$StartedAtUtc
    )

    if ($null -eq $ProcessId -or [string]::IsNullOrWhiteSpace([string]$StartedAtUtc)) {
        return $false
    }
    try {
        $process = Get-Process -Id ([int]$ProcessId) -ErrorAction Stop
        $expected = [DateTime]::Parse(
            [string]$StartedAtUtc,
            [Globalization.CultureInfo]::InvariantCulture,
            [Globalization.DateTimeStyles]::RoundtripKind
        ).ToUniversalTime()
        $actual = $process.StartTime.ToUniversalTime()
        return [Math]::Abs(($actual - $expected).TotalSeconds) -lt 2
    }
    catch {
        return $false
    }
}

function Stop-OwnedProcessTree {
    param([Parameter(Mandatory = $true)][int]$RootProcessId)

    $descendants = @()
    try {
        $processes = @(Get-CimInstance Win32_Process -ErrorAction Stop)
        $frontier = @($RootProcessId)
        while ($frontier.Count -gt 0) {
            $next = @()
            foreach ($parentId in $frontier) {
                $children = @($processes | Where-Object { $_.ParentProcessId -eq $parentId })
                foreach ($child in $children) {
                    $descendants += [int]$child.ProcessId
                    $next += [int]$child.ProcessId
                }
            }
            $frontier = $next
        }
    }
    catch {
        $descendants = @()
    }

    [Array]::Reverse($descendants)
    foreach ($processId in $descendants) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }
    Stop-Process -Id $RootProcessId -Force -ErrorAction SilentlyContinue
}

function Protect-DiagnosticText {
    param([Parameter(Mandatory = $true)][string]$Text)

    $safe = $Text -replace "(?i)(DISCORDTALK_DISCORD_TOKEN\s*(?:=|:)\s*)\S+", '$1<redacted>'
    $safe = $safe -replace "(?i)(authorization:\s*(?:bot|bearer)\s+)\S+", '$1<redacted>'
    return $safe
}

function Invoke-EnvironmentCheck {
    param(
        [Parameter(Mandatory = $true)][string]$Argument,
        [Parameter(Mandatory = $true)][string]$Description,
        [Parameter(Mandatory = $true)][string]$FailureHint
    )

    Write-StartupStatus "INFO" ("Checking {0}..." -f $Description)
    $previousPreference = $ErrorActionPreference
    $output = @()
    $exitCode = 1
    try {
        $ErrorActionPreference = "Continue"
        $output = @(& $PythonExe -m scripts.check_environment $Argument 2>&1)
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }

    if ($exitCode -ne 0) {
        foreach ($line in $output) {
            $safeLine = Protect-DiagnosticText ([string]$line)
            if (-not [string]::IsNullOrWhiteSpace($safeLine)) {
                Write-Host ("       {0}" -f $safeLine)
            }
        }
        throw $FailureHint
    }
    Write-StartupStatus "OK" $Description
}

function Get-ConfiguredModel {
    if (Test-Path -LiteralPath $AssistantConfigFile -PathType Leaf) {
        try {
            $assistantConfig = Get-Content -Raw -LiteralPath $AssistantConfigFile | ConvertFrom-Json
            $modelProperty = $assistantConfig.PSObject.Properties["model"]
            if ($null -ne $modelProperty -and $null -ne $modelProperty.Value) {
                $nameProperty = $modelProperty.Value.PSObject.Properties["name"]
                if ($null -ne $nameProperty) {
                    $jsonModel = [string]$nameProperty.Value
                    if (-not [string]::IsNullOrWhiteSpace($jsonModel)) {
                        return $jsonModel.Trim()
                    }
                }
            }
        }
        catch {
            throw "Could not read config\assistant.json: $($_.Exception.Message)"
        }
    }

    if (-not (Test-Path -LiteralPath $EnvironmentFile -PathType Leaf)) {
        throw ".env is missing. Copy .env.example to .env and fill in the existing local configuration."
    }

    foreach ($line in Get-Content -LiteralPath $EnvironmentFile) {
        if ($line -match "^\s*DISCORDTALK_LLM_MODEL\s*=\s*(.*?)\s*$") {
            $value = $Matches[1].Trim()
            if (
                $value.Length -ge 2 -and
                (($value.StartsWith('"') -and $value.EndsWith('"')) -or
                 ($value.StartsWith("'") -and $value.EndsWith("'")))
            ) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            if (-not [string]::IsNullOrWhiteSpace($value)) {
                return $value
            }
        }
    }
    return "qwen3:8b"
}

function Get-OllamaStatus {
    try {
        $response = Invoke-RestMethod -Uri ("{0}/api/tags" -f $OllamaApiRoot) `
            -Method Get -TimeoutSec 2
        $names = @($response.models | ForEach-Object { [string]$_.name })
        return [pscustomobject]@{ Ready = $true; Models = $names }
    }
    catch {
        return [pscustomobject]@{ Ready = $false; Models = @() }
    }
}

function Wait-ForOllama {
    param([Parameter(Mandatory = $true)][int]$TimeoutSeconds)

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        $status = Get-OllamaStatus
        if ($status.Ready) {
            return $status
        }
        Start-Sleep -Milliseconds 500
    } while ([DateTime]::UtcNow -lt $deadline)

    throw ("Ollama did not become ready at {0} within {1} seconds." -f `
        $OllamaApiRoot, $TimeoutSeconds)
}

function Test-OllamaServeProcess {
    try {
        $servers = @(Get-CimInstance Win32_Process -Filter "Name = 'ollama.exe'" | Where-Object {
            $_.CommandLine -match "(?i)(^|\s)serve(\s|$)"
        })
        return $servers.Count -gt 0
    }
    catch {
        return $false
    }
}

function Start-OllamaWindow {
    param([Parameter(Mandatory = $true)][string]$OllamaPath)

    $escapedPath = $OllamaPath.Replace("'", "''")
    $childScript = @"
`$Host.UI.RawUI.WindowTitle = "DiscordTalk - Ollama"
& '$escapedPath' serve
`$ollamaExitCode = `$LASTEXITCODE
if (`$ollamaExitCode -ne 0) {
    Write-Host "Ollama exited with code `$ollamaExitCode." -ForegroundColor Red
    [void](Read-Host "Press Enter to close this window")
}
exit `$ollamaExitCode
"@
    $encodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($childScript))
    $powerShellExe = Join-Path $PSHOME "powershell.exe"
    return Start-Process -FilePath $powerShellExe `
        -ArgumentList @(
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-EncodedCommand", $encodedCommand
        ) `
        -WorkingDirectory $RepoRoot `
        -WindowStyle Normal `
        -PassThru
}

function Remove-StateWhenUnused {
    param([Parameter(Mandatory = $true)][System.Collections.IDictionary]$State)

    $ownedOllamaIsRunning = $State.OllamaStartedByLauncher -and
        (Test-OwnedProcess $State.OllamaLauncherPid $State.OllamaLauncherStartedAtUtc)
    if ($null -eq $State.BotPid -and -not $ownedOllamaIsRunning) {
        Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    }
    else {
        Save-LauncherState $State
    }
}

try {
    try {
        $Host.UI.RawUI.WindowTitle = "DiscordTalk - Bot"
    }
    catch {
        # A non-interactive host may not expose a window title.
    }
    Set-Location -LiteralPath $RepoRoot
    [Environment]::CurrentDirectory = $RepoRoot

    Write-Host "DiscordTalk Startup"
    Write-Host "-------------------"

    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        throw ("The existing .venv-tts environment was not found at {0}. " +
            "This launcher does not create environments or install packages.") -f $PythonExe
    }

    $pythonVersionText = (& $PythonExe -c `
        "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" `
        2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "The .venv-tts Python executable could not be started."
    }
    try {
        $pythonVersion = [Version]$pythonVersionText
    }
    catch {
        throw "The .venv-tts Python version could not be identified."
    }
    if ($pythonVersion.Major -ne 3 -or $pythonVersion.Minor -lt 11 -or $pythonVersion.Minor -gt 12) {
        throw (".venv-tts must use Python 3.11 or 3.12 for Kokoro; found Python {0}." -f `
            $pythonVersionText)
    }
    Write-StartupStatus "OK" ("Python {0} environment" -f $pythonVersionText)

    if (-not (Test-Path -LiteralPath $EnvironmentFile -PathType Leaf)) {
        throw ".env is missing. Copy .env.example to .env and fill in the existing local configuration."
    }
    Write-StartupStatus "OK" "Existing .env found (contents hidden)"

    Invoke-EnvironmentCheck "--discord-only" "Discord dependencies and configuration" `
        'Discord preflight failed. Run .venv-tts\Scripts\discordtalk-check.exe --discord-only for details.'
    Invoke-EnvironmentCheck "--tts-only" "Kokoro TTS and speaker output" `
        'Kokoro preflight failed. Run .venv-tts\Scripts\discordtalk-check.exe --tts-only for details.'

    $ollamaCommand = Get-Command "ollama.exe" -ErrorAction SilentlyContinue
    if ($null -eq $ollamaCommand -or [string]::IsNullOrWhiteSpace($ollamaCommand.Path)) {
        throw "ollama.exe is not installed or is not on PATH. Install Ollama, then open a new terminal."
    }
    Write-StartupStatus "OK" ("Ollama installed at {0}" -f $ollamaCommand.Path)

    $state = Read-LauncherState
    if ($null -ne $state.BotPid) {
        if (Test-OwnedProcess $state.BotPid $state.BotStartedAtUtc) {
            if ($PreflightOnly) {
                Write-StartupStatus "OK" "Existing launcher-owned DiscordTalk bot is running"
            }
            else {
                throw "DiscordTalk is already running from this launcher. Use stop-discordtalk.bat first."
            }
        }
        else {
            $state.BotPid = $null
            $state.BotStartedAtUtc = $null
            $state.BotExecutable = $null
        }
    }

    $ollamaStatus = Get-OllamaStatus
    if ($ollamaStatus.Ready) {
        Write-StartupStatus "OK" "Ollama server already running"
    }
    else {
        Write-StartupStatus "INFO" "Ollama is not reachable yet."
        if (Test-OllamaServeProcess) {
            Write-StartupStatus "INFO" "An existing Ollama server process is starting; waiting without creating a duplicate."
            $ollamaStatus = Wait-ForOllama $OllamaWaitSeconds
        }
        else {
            Write-StartupStatus "INFO" "Starting Ollama in a separate window..."
            $ollamaLauncher = Start-OllamaWindow $ollamaCommand.Path
            $state.OllamaStartedByLauncher = $true
            $state.OllamaLauncherPid = $ollamaLauncher.Id
            $state.OllamaLauncherStartedAtUtc = $ollamaLauncher.StartTime.ToUniversalTime().ToString("o")
            Save-LauncherState $state
            try {
                $ollamaStatus = Wait-ForOllama $OllamaWaitSeconds
            }
            catch {
                if (Test-OwnedProcess $state.OllamaLauncherPid $state.OllamaLauncherStartedAtUtc) {
                    Stop-OwnedProcessTree ([int]$state.OllamaLauncherPid)
                }
                $state.OllamaStartedByLauncher = $false
                $state.OllamaLauncherPid = $null
                $state.OllamaLauncherStartedAtUtc = $null
                Remove-StateWhenUnused $state
                throw
            }
        }
        Write-StartupStatus "OK" "Ollama ready"
    }

    if ($state.OllamaStartedByLauncher -and
        -not (Test-OwnedProcess $state.OllamaLauncherPid $state.OllamaLauncherStartedAtUtc)) {
        $state.OllamaStartedByLauncher = $false
        $state.OllamaLauncherPid = $null
        $state.OllamaLauncherStartedAtUtc = $null
    }

    $configuredModel = Get-ConfiguredModel
    $availableModels = @($ollamaStatus.Models)
    if ($availableModels -notcontains $configuredModel) {
        throw ("Configured Ollama model '{0}' is not installed. Run: ollama pull {0}" -f $configuredModel)
    }
    Write-StartupStatus "OK" ("LLM model available ({0})" -f $configuredModel)

    Invoke-EnvironmentCheck "--llm-only" "local LLM endpoint" `
        'LLM preflight failed. Run .venv-tts\Scripts\discordtalk-check.exe --llm-only for details.'

    $botCommand = $null
    $botArguments = @()
    if (Test-Path -LiteralPath $BotExe -PathType Leaf) {
        $botCommand = $BotExe
        Write-StartupStatus "OK" "DiscordTalk console command installed"
    }
    elseif (Test-Path -LiteralPath $BotModule -PathType Leaf) {
        $botCommand = $PythonExe
        $botArguments = @("-m", "apps.discord_bot.main")
        Write-StartupStatus "WARN" "Console command is missing; using the Python module fallback"
    }
    else {
        throw "DiscordTalk bot entry point is missing from the repository."
    }

    if ($PreflightOnly) {
        Write-Host ""
        Write-StartupStatus "OK" "Preflight complete; the bot was not started"
        Remove-StateWhenUnused $state
        exit 0
    }

    Write-Host ""
    Write-StartupStatus "INFO" "Starting DiscordTalk bot..."
    $botProcess = $null
    $botExitCode = 1
    try {
        $processInfo = New-Object System.Diagnostics.ProcessStartInfo
        $processInfo.FileName = $botCommand
        $processInfo.WorkingDirectory = $RepoRoot
        $processInfo.UseShellExecute = $false
        $processInfo.CreateNoWindow = $false
        if ($botArguments.Count -gt 0) {
            $processInfo.Arguments = $botArguments -join " "
        }
        $botProcess = New-Object System.Diagnostics.Process
        $botProcess.StartInfo = $processInfo
        if (-not $botProcess.Start()) {
            throw "Windows did not start the DiscordTalk bot process."
        }
        $state.BotPid = $botProcess.Id
        $state.BotStartedAtUtc = $botProcess.StartTime.ToUniversalTime().ToString("o")
        $state.BotExecutable = $botCommand
        $state.StopRequested = $false
        Save-LauncherState $state

        $botProcess.WaitForExit()
        $botExitCode = $botProcess.ExitCode
    }
    finally {
        $latestState = Read-LauncherState
        $stopWasRequested = [bool]$latestState.StopRequested
        $latestState.BotPid = $null
        $latestState.BotStartedAtUtc = $null
        $latestState.BotExecutable = $null
        $latestState.StopRequested = $false
        Remove-StateWhenUnused $latestState
        if ($stopWasRequested) {
            $botExitCode = 0
        }
    }

    if ($botExitCode -eq 0) {
        Write-StartupStatus "OK" "DiscordTalk bot stopped cleanly"
    }
    else {
        Write-StartupStatus "ERROR" ("DiscordTalk bot exited with code {0}" -f $botExitCode)
    }
    exit $botExitCode
}
catch {
    Write-Host ""
    Write-StartupStatus "ERROR" $_.Exception.Message
    exit 1
}
