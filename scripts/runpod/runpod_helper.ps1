<#
.SYNOPSIS
    Helper script for managing Runpod GPU training pods for agudo2 from Windows.

.EXAMPLES
    .\scripts\runpod\runpod_helper.ps1 check
    .\scripts\runpod\runpod_helper.ps1 gpus
    .\scripts\runpod\runpod_helper.ps1 create-volume -VolumeName agudo2-data -SizeGb 50 -DataCenter US-TX-3
    .\scripts\runpod\runpod_helper.ps1 create-pod -PodName agudo2-train -GpuId "NVIDIA GeForce RTX 4090" -NetworkVolumeId <vol-id>
    .\scripts\runpod\runpod_helper.ps1 sync -SshHost <host> -SshPort <port> -KeyPath "$env:USERPROFILE\.ssh\id_ed25519_runpod_step_editx"
    .\scripts\runpod\runpod_helper.ps1 bootstrap -SshHost <host> -SshPort <port> -KeyPath "$env:USERPROFILE\.ssh\id_ed25519_runpod_step_editx"
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("check", "gpus", "datacenters", "create-volume", "create-pod", "ssh-info", "sync", "bootstrap", "stop-pod", "delete-pod")]
    [string]$Action,

    [string]$PodId,
    [string]$PodName = "agudo2-train",
    [string]$GpuId = "NVIDIA RTX PRO 4500 Blackwell",
    [string]$Image = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404",
    [string]$CloudType = "SECURE",
    [string]$NetworkVolumeId = "xhyw9g8dbn",
    [string]$DataCenter = "EU-RO-1",
    [string]$VolumeName = "agudo2-workspace",
    [int]$SizeGb = 20,
    [int]$ContainerDiskGb = 30,
    [string[]]$Env = @(),
    [switch]$DisableTelemetry,

    [string]$SshHost,
    [int]$SshPort = 22,
    [string]$SshUser = "root",
    [string]$KeyPath,
    [string]$RemoteDir = "/workspace/agudo2"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$LocalRunpodCtl = Join-Path $RepoRoot "bin\runpodctl.exe"

if (Test-Path $LocalRunpodCtl) {
    $RunpodCtl = $LocalRunpodCtl
} elseif (Get-Command runpodctl -ErrorAction SilentlyContinue) {
    $RunpodCtl = "runpodctl"
} else {
    throw "runpodctl not found at $LocalRunpodCtl or on PATH."
}

function Invoke-Runpod {
    param([string[]]$Arguments)
    & $RunpodCtl @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "runpodctl failed with exit code $LASTEXITCODE"
    }
}

function Get-SshArgs {
    if (-not $SshHost) { throw "Specify -SshHost (from 'runpodctl ssh info <pod-id>')." }
    $resolvedKey = $KeyPath
    if (-not $resolvedKey) {
        foreach ($candidate in @(
            "$env:USERPROFILE\.ssh\id_ed25519_runpod_step_editx",
            "$env:USERPROFILE\.ssh\id_rsa"
        )) {
            if (Test-Path $candidate) {
                $resolvedKey = $candidate
                break
            }
        }
    }
    $args = @(
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "BatchMode=yes",
        "-p", "$SshPort"
    )
    if ($resolvedKey -and (Test-Path $resolvedKey)) {
        $args += @("-i", $resolvedKey)
    }
    return $args
}

switch ($Action) {
    "check" {
        Write-Host "==> runpodctl version" -ForegroundColor Cyan
        & $RunpodCtl version
        Write-Host "`n==> Account" -ForegroundColor Cyan
        Invoke-Runpod @("user")
        Write-Host "`n==> Registered SSH keys" -ForegroundColor Cyan
        Invoke-Runpod @("ssh", "list-keys")
        Write-Host "`n==> Network volumes" -ForegroundColor Cyan
        Invoke-Runpod @("network-volume", "list")
        Write-Host "`n==> Pods" -ForegroundColor Cyan
        Invoke-Runpod @("pod", "list")
    }

    "gpus" {
        Invoke-Runpod @("gpu", "list")
    }

    "datacenters" {
        Invoke-Runpod @("datacenter", "list")
    }

    "create-volume" {
        if (-not $DataCenter) { throw "Specify -DataCenter (check available DCs with 'datacenters')." }
        Invoke-Runpod @(
            "network-volume", "create",
            "--name", $VolumeName,
            "--size", "$SizeGb",
            "--data-center-id", $DataCenter
        )
    }

    "create-pod" {
        $createArgs = @(
            "pod", "create",
            "--name", $PodName,
            "--image", $Image,
            "--gpu-id", $GpuId,
            "--cloud-type", $CloudType,
            "--container-disk-in-gb", "$ContainerDiskGb",
            "--ports", "8888/http,6006/http,22/tcp",
            "--ssh",
            "--wait"
        )
        if ($NetworkVolumeId) {
            $createArgs += @("--network-volume-id", $NetworkVolumeId, "--volume-mount-path", "/workspace")
        } else {
            $createArgs += @("--volume-in-gb", "$SizeGb", "--volume-mount-path", "/workspace")
        }
        if ($DataCenter) {
            $createArgs += @("--data-center-ids", $DataCenter)
        }
        $effectiveEnv = @()
        if (-not $DisableTelemetry) {
            $explicitKeys = @{}
            foreach ($ev in $Env) {
                if ($ev -and $ev.Contains("=")) {
                    $explicitKeys[$ev.Split("=", 2)[0].Trim()] = $true
                }
            }
            foreach ($pair in @(
                @("AGUDO_TELEMETRY_URL", "{{ RUNPOD_SECRET_AGUDO_TELEMETRY_URL }}"),
                @("AGUDO_INGEST_TOKEN", "{{ RUNPOD_SECRET_AGUDO_INGEST_TOKEN }}")
            )) {
                if (-not $explicitKeys.ContainsKey($pair[0])) {
                    $effectiveEnv += "$($pair[0])=$($pair[1])"
                }
            }
        }
        foreach ($ev in $Env) {
            if ($ev) {
                $effectiveEnv += $ev
            }
        }
        foreach ($ev in $effectiveEnv) {
            $createArgs += @("--env", $ev)
        }
        Invoke-Runpod $createArgs
    }

    "ssh-info" {
        if (-not $PodId) { throw "Specify -PodId." }
        Invoke-Runpod @("ssh", "info", $PodId)
    }

    "sync" {
        $sshArgs = Get-SshArgs
        Write-Host "==> Syncing $RepoRoot -> ${SshUser}@${SshHost}:${RemoteDir}" -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tarExcludes = @(
                "--exclude=.git",
                "--exclude=.env",
                "--exclude=.env.*",
                "--exclude=bin",
                "--exclude=build",
                "--exclude=sim_core/build",
                "--exclude=sim_core/v3/target",
                "--exclude=sim_core/*.pyd",
                "--exclude=sim_core/*.so",
                "--exclude=.venv",
                "--exclude=__pycache__",
                "--exclude=.pytest_cache",
                "--exclude=.ruff_cache",
                "--exclude=agudo-main.zip",
                "--exclude=runs",
                "--exclude=checkpoints",
                "--exclude=wandb"
            )
            # Avoid PowerShell 5.1 text-pipeline corruption of binary streams: archive to temp file, scp, then extract.
            $tmpArchive = Join-Path ([System.IO.Path]::GetTempPath()) ("agudo2-sync-" + [System.Guid]::NewGuid().ToString("N") + ".tar.gz")
            try {
                & tar.exe -czf $tmpArchive @tarExcludes .
                if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }
                $scpArgs = @("-P", "$SshPort", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "BatchMode=yes")
                for ($i = 0; $i -lt $sshArgs.Count; $i++) {
                    if ($sshArgs[$i] -eq "-i" -and ($i + 1) -lt $sshArgs.Count) {
                        $scpArgs += @("-i", $sshArgs[$i + 1])
                    }
                }
                & scp.exe @scpArgs $tmpArchive "${SshUser}@${SshHost}:/tmp/agudo2-sync.tar.gz"
                if ($LASTEXITCODE -ne 0) { throw "scp failed with exit code $LASTEXITCODE" }
                & ssh.exe @sshArgs "${SshUser}@${SshHost}" "mkdir -p '$RemoteDir' && tar -xzf /tmp/agudo2-sync.tar.gz -C '$RemoteDir' && rm -f /tmp/agudo2-sync.tar.gz"
                if ($LASTEXITCODE -ne 0) { throw "remote extract failed with exit code $LASTEXITCODE" }
            } finally {
                Remove-Item -Force $tmpArchive -ErrorAction SilentlyContinue
            }
        } finally {
            Pop-Location
        }
        Write-Host "==> Sync complete." -ForegroundColor Green
    }

    "bootstrap" {
        $sshArgs = Get-SshArgs
        Write-Host "==> Running bootstrap_pod.sh on ${SshHost}..." -ForegroundColor Cyan
        & ssh.exe @sshArgs "${SshUser}@${SshHost}" "sed -i 's/\r$//' '$RemoteDir/scripts/runpod/bootstrap_pod.sh' && AGUDO_REPO_DIR='$RemoteDir' bash '$RemoteDir/scripts/runpod/bootstrap_pod.sh'"
        if ($LASTEXITCODE -ne 0) { throw "Bootstrap failed with exit code $LASTEXITCODE" }
    }

    "stop-pod" {
        if (-not $PodId) { throw "Specify -PodId." }
        Invoke-Runpod @("pod", "stop", $PodId)
    }

    "delete-pod" {
        if (-not $PodId) { throw "Specify -PodId." }
        Invoke-Runpod @("pod", "delete", $PodId)
    }
}
