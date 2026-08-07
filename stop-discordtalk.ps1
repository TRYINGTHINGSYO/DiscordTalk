#Requires -Version 5.1

[CmdletBinding()]
param(
    [switch]$KeepOllama
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$LocalAppData = [Environment]::GetFolderPath("LocalApplicationData")
$StateDirectory = Join-Path $LocalAppData "DiscordTalk"

function Write-StopStatus {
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

function Read-LauncherState {
    if (-not (Test-Path -LiteralPath $StatePath -PathType Leaf)) {
        return $null
    }
    return Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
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

try {
    Write-Host "DiscordTalk Stop"
    Write-Host "----------------"

    $state = Read-LauncherState
    if ($null -eq $state) {
        Write-StopStatus "OK" "No launcher-owned DiscordTalk processes are recorded"
        exit 0
    }

    $state.StopRequested = $true
    $state | ConvertTo-Json | Set-Content -LiteralPath $StatePath -Encoding UTF8

    if (Test-OwnedProcess $state.BotPid $state.BotStartedAtUtc) {
        Write-StopStatus "INFO" "Stopping the launcher-owned DiscordTalk bot..."
        Stop-OwnedProcessTree ([int]$state.BotPid)
        Write-StopStatus "OK" "DiscordTalk bot stopped"
    }
    elseif ($null -ne $state.BotPid) {
        Write-StopStatus "WARN" "The recorded bot process is no longer running; no unrelated process was stopped"
    }
    else {
        Write-StopStatus "OK" "DiscordTalk bot is not running"
    }
    $state.BotPid = $null
    $state.BotStartedAtUtc = $null
    $state.BotExecutable = $null

    if ($KeepOllama) {
        if ($state.OllamaStartedByLauncher -and
            (Test-OwnedProcess $state.OllamaLauncherPid $state.OllamaLauncherStartedAtUtc)) {
            Write-StopStatus "OK" "Launcher-owned Ollama server left running (-KeepOllama)"
        }
        else {
            Write-StopStatus "OK" "No launcher-owned Ollama server is running"
        }
    }
    elseif ($state.OllamaStartedByLauncher -and
        (Test-OwnedProcess $state.OllamaLauncherPid $state.OllamaLauncherStartedAtUtc)) {
        Write-StopStatus "INFO" "Stopping the Ollama server started by DiscordTalk..."
        Stop-OwnedProcessTree ([int]$state.OllamaLauncherPid)
        Write-StopStatus "OK" "Launcher-owned Ollama server stopped"
        $state.OllamaStartedByLauncher = $false
        $state.OllamaLauncherPid = $null
        $state.OllamaLauncherStartedAtUtc = $null
    }
    elseif ($state.OllamaStartedByLauncher) {
        Write-StopStatus "WARN" "The recorded Ollama process is no longer running; no unrelated process was stopped"
        $state.OllamaStartedByLauncher = $false
        $state.OllamaLauncherPid = $null
        $state.OllamaLauncherStartedAtUtc = $null
    }
    else {
        Write-StopStatus "OK" "Existing Ollama server was not launcher-owned and was left running"
    }

    if ($KeepOllama -and $state.OllamaStartedByLauncher) {
        $state | ConvertTo-Json | Set-Content -LiteralPath $StatePath -Encoding UTF8
    }
    else {
        Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    }
    exit 0
}
catch {
    Write-Host ""
    Write-StopStatus "ERROR" $_.Exception.Message
    exit 1
}
