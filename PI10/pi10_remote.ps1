<#
.SYNOPSIS
  Control the PI10 V7 GPU workers on the GPU server from this PC.

.DESCRIPTION
  -Status  show what runs (default when no switch is given)
  -Sync    copy the changed V7 files (script, config, launcher) to the server and check them
  -Stop    stop the workers cleanly (each job finishes its cleanup and releases its lock)
  -Start   start the workers (a GPU that is already running is left alone)
  Switches can be combined; they always run in the order Sync, Stop, Start, Status.

.EXAMPLE
  .\pi10_remote.ps1                         # status
  .\pi10_remote.ps1 -Sync                   # only copy; running jobs keep the old version
  .\pi10_remote.ps1 -Sync -Stop -Start      # update and restart
  .\pi10_remote.ps1 -Stop -Gpus 1           # stop only GPU 1
  .\pi10_remote.ps1 -Stop -Force            # kill at once and remove the killed jobs' locks
  .\pi10_remote.ps1 -Stop -DryRun           # show what -Stop would do

.NOTES
  Server, folders and qarchive login come from pi10_remote.local.json (private, not in git).
  Make it once from pi10_remote.example.json.
#>
param(
    [switch]$Sync,
    [switch]$Stop,
    [switch]$Start,
    [switch]$Status,
    [switch]$Force,
    [switch]$DryRun,
    [int[]]$Gpus = @(0, 1),
    [string[]]$Files = @(
        "predict_gpu_remote_V7.py",
        "predict_gpu_configV7.json",
        "remote_start_gpu_workers.sh"
    ),
    [string]$Remote = "",
    [string]$RemoteDir = "",
    [int]$StopTimeoutSeconds = 900
)

$ErrorActionPreference = "Stop"
$CtlScript = "pi10_remote_ctl.sh"
$Launcher = "remote_start_gpu_workers.sh"
# -n (in Invoke-Ctl): ssh does not read from this console, so it cannot hang waiting for input.
$SshOptions = @(
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=4"
)

# --- Private settings (pi10_remote.local.json, git-ignored) ---
$SettingsPath = Join-Path $PSScriptRoot "pi10_remote.local.json"
if (-not (Test-Path -LiteralPath $SettingsPath)) {
    throw "Missing $SettingsPath. Copy pi10_remote.example.json to pi10_remote.local.json and fill in your server details."
}
$Settings = Get-Content -LiteralPath $SettingsPath -Raw | ConvertFrom-Json
function Get-Setting([string]$Name, [bool]$Required = $true) {
    $value = $Settings.PSObject.Properties[$Name]
    if ($null -eq $value -or [string]::IsNullOrWhiteSpace([string]$value.Value)) {
        if ($Required) { throw "Setting '$Name' is missing in $SettingsPath." }
        return ""
    }
    return [string]$value.Value
}
if (-not $Remote) { $Remote = Get-Setting "remote" }
if (-not $RemoteDir) { $RemoteDir = Get-Setting "remote_dir" }
# Passed to the scripts on the server (they hold no personal paths themselves).
$ServerEnv = @(
    "PI10_REMOTE_ENV_DIR='$(Get-Setting 'remote_env')'"
    "PI10_QARCHIVE_ROOT='$(Get-Setting 'qarchive_root')'"
    "PI10_QARCHIVE_USER='$(Get-Setting 'qarchive_user' $false)'"
    "PI10_QARCHIVE_DOMAIN='$(Get-Setting 'qarchive_domain' $false)'"
) -join " "

if (-not ($Sync -or $Stop -or $Start -or $Status)) { $Status = $true }
$gpuArgs = ($Gpus | ForEach-Object { [string]$_ }) -join " "

function Get-RemoteHashes([string[]]$Names) {
    $out = & ssh -n @SshOptions $Remote "cd '$RemoteDir' && md5sum $($Names -join ' ') 2>/dev/null; true"
    if ($LASTEXITCODE -ne 0) { throw "Cannot reach $Remote (ssh exit $LASTEXITCODE)." }
    $hashes = @{}
    foreach ($line in $out) {
        if ($line -match '^([0-9a-f]{32})\s+(.+)$') { $hashes[$Matches[2].Trim()] = $Matches[1] }
    }
    return $hashes
}

function Send-ChangedFiles([string[]]$Names) {
    foreach ($name in $Names) {
        if (-not (Test-Path -LiteralPath $name)) { throw "Missing local file: $PSScriptRoot\$name" }
        if ($name -like "*.sh" -and ([IO.File]::ReadAllText((Resolve-Path $name)) -match "`r")) {
            throw "$name has Windows line endings (CRLF). In VS Code: click 'CRLF' in the status bar, choose LF, save."
        }
        if ($name -like "*.json") {
            try { $null = Get-Content -LiteralPath $name -Raw | ConvertFrom-Json }
            catch { throw "$name is not valid JSON: $($_.Exception.Message)" }
        }
    }

    $remoteHashes = Get-RemoteHashes $Names
    $changed = @()
    foreach ($name in $Names) {
        $localHash = (Get-FileHash -Algorithm MD5 -LiteralPath $name).Hash.ToLower()
        if ($remoteHashes[$name] -eq $localHash) { Write-Host "  unchanged: $name" }
        else { $changed += $name }
    }
    if (-not $changed) { return @() }

    & scp -q @SshOptions @changed "${Remote}:$RemoteDir/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed (exit $LASTEXITCODE)." }

    $remoteHashes = Get-RemoteHashes $changed
    foreach ($name in $changed) {
        $localHash = (Get-FileHash -Algorithm MD5 -LiteralPath $name).Hash.ToLower()
        if ($remoteHashes[$name] -ne $localHash) { throw "Copy of $name did not arrive intact." }
        Write-Host "  copied   : $name"
    }
    return $changed
}

function Invoke-Ctl([string]$Command, [string]$Env = "") {
    # Out-Host: show the server's messages here (a function would otherwise return them).
    & ssh -n @SshOptions $Remote "$ServerEnv $Env bash '$RemoteDir/$CtlScript' $Command $gpuArgs" | Out-Host
    return $LASTEXITCODE
}

Push-Location $PSScriptRoot
try {
    # The two small control scripts on the server are always kept up to date.
    $null = Send-ChangedFiles @($CtlScript, $Launcher)

    if ($Sync) {
        Write-Host "`n=== SYNC -> ${Remote}:$RemoteDir"
        $changed = Send-ChangedFiles $Files
        if ((Invoke-Ctl "check") -ne 0) { throw "Check on the server failed; nothing started." }
        if ($changed -and -not $Stop) {
            Write-Host "  Note: running jobs keep the version they started with; use -Stop -Start to switch."
        }
    }

    if ($Stop) {
        Write-Host "`n=== STOP GPU(s) $gpuArgs"
        $cmd = if ($Force) { "forcestop" } else { "stop" }
        $ctlEnv = "PI10_STOP_TIMEOUT=$StopTimeoutSeconds" + $(if ($DryRun) { " PI10_DRY_RUN=1" } else { "" })
        $code = Invoke-Ctl $cmd $ctlEnv
        if ($code -ne 0) { throw "Stop did not finish (exit $code); not starting." }
    }

    if ($Start) {
        if ($DryRun) { Write-Host "`n=== START skipped (dry run)" }
        else {
            Write-Host "`n=== START GPU(s) $gpuArgs"
            if ((Invoke-Ctl "start") -ne 0) { throw "Start failed (see the messages above)." }
        }
    }

    if ($Status -or $Start) {
        Write-Host "`n=== STATUS"
        $null = Invoke-Ctl "status"
    }
}
finally {
    Pop-Location
}
