$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$BaselinesDir = Join-Path $RepoRoot "baselines"

New-Item -ItemType Directory -Force -Path $BaselinesDir | Out-Null

function Ensure-GitRepo {
    param(
        [string]$Name,
        [string]$Url,
        [string]$TargetDir
    )

    if (Test-Path (Join-Path $TargetDir ".git")) {
        Write-Host "[setup_baselines] $Name already cloned at $TargetDir; updating submodules..."
        git -C $TargetDir submodule update --init --recursive
        if ($LASTEXITCODE -ne 0) {
            throw "Failed updating submodules for $Name"
        }
        return
    }

    if (Test-Path $TargetDir) {
        Write-Host "[setup_baselines] Removing incomplete directory $TargetDir..."
        Remove-Item -Recurse -Force $TargetDir
    }

    Write-Host "[setup_baselines] Cloning $Name from $Url into $TargetDir..."
    git clone --recursive --depth 1 $Url $TargetDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed cloning $Name from $Url"
    }
    git -C $TargetDir submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) {
        throw "Failed initializing submodules for $Name"
    }
}

Ensure-GitRepo -Name "dr" -Url "https://github.com/Matthias-Merzenich/dr.git" -TargetDir (Join-Path $BaselinesDir "dr")
Ensure-GitRepo -Name "drift" -Url "https://github.com/LuveelVoom/drift.git" -TargetDir (Join-Path $BaselinesDir "drift")
Ensure-GitRepo -Name "apgmera" -Url "https://gitlab.com/apgoucher/apgmera.git" -TargetDir (Join-Path $BaselinesDir "apgmera")
Ensure-GitRepo -Name "ikpx2" -Url "https://gitlab.com/apgoucher/ikpx2.git" -TargetDir (Join-Path $BaselinesDir "ikpx2")

Write-Host "[setup_baselines] All 4 baseline repositories cloned successfully into $BaselinesDir"
