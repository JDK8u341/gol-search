#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Native Windows build helper for golx (LLVM Clang or MSYS2/MinGW-w64).
    Windows 原生编译脚本（支持 LLVM Clang 或 MSYS2/MinGW-w64，自动启用完整 AVX-512/AVX2 SIMD）。
.EXAMPLE
    .\scripts\build.ps1
    .\scripts\build.ps1 -Compiler g++ -BuildDir build_mingw
    .\scripts\build.ps1 -ExtraCmakeArgs "-DGOLX_ENABLE_CUDA=ON"
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build_win",
    [string]$BuildType = "Release",
    [string]$Compiler = "",
    [string[]]$ExtraCmakeArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FullBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RootDir $BuildDir }

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake not found in PATH. Please install CMake >= 3.20."
}

# Resolve C++ compiler (prefer clang++ or g++ for full AVX-512/AVX2 Tile24 target attributes)
if ([string]::IsNullOrWhiteSpace($Compiler)) {
    if (Get-Command clang++ -ErrorAction SilentlyContinue) {
        $Compiler = (Get-Command clang++).Source
    } elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
        $Compiler = (Get-Command g++).Source
    } else {
        throw "Neither clang++ (LLVM) nor g++ (MSYS2/MinGW-w64) was found in PATH."
    }
} else {
    $resolved = Get-Command $Compiler -ErrorAction SilentlyContinue
    if ($resolved) { $Compiler = $resolved.Source }
}

$CompilerVersion = (& $Compiler --version | Out-String)
$IsMsvcTargetClang = ($CompilerVersion -match "clang") -and ($CompilerVersion -match "windows-msvc")

$NinjaPath = $null
if (Get-Command ninja -ErrorAction SilentlyContinue) {
    $NinjaPath = (Get-Command ninja).Source
}

$VsPath = $null
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $VsWhere) {
    $VsPath = (& $VsWhere -latest -products * -property installationPath 2>$null | Select-Object -First 1)
    if ($VsPath -and -not $NinjaPath) {
        $VsNinja = Join-Path $VsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
        if (Test-Path $VsNinja) {
            $NinjaPath = $VsNinja
        }
    }
}

$GeneratorArgs = @()
if ($NinjaPath) {
    $GeneratorArgs = @("-G", "Ninja")
} elseif (Get-Command mingw32-make -ErrorAction SilentlyContinue) {
    $GeneratorArgs = @("-G", "MinGW Makefiles")
}

$ExtraArgsStr = ($ExtraCmakeArgs -join " ")

if ($IsMsvcTargetClang) {
    if (-not $VsPath) {
        throw "LLVM clang++ targets x86_64-pc-windows-msvc, which requires Visual Studio / VS Build Tools (Windows SDK + MSVC CRT)."
    }
    $VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $VcVars)) {
        throw "vcvars64.bat not found at '$VcVars'. Install the 'Desktop development with C++' workload in VS Build Tools."
    }
    if (-not $NinjaPath) {
        throw "Ninja was not found. Install Ninja (or the CMake tools component in VS Build Tools) to build with clang++."
    }

    $NinjaDir = Split-Path -Parent $NinjaPath
    $CompilerDir = Split-Path -Parent $Compiler
    $CompilerCmake = $Compiler -replace '\\', '/'
    $RootCmake = $RootDir -replace '\\', '/'
    $BuildCmake = $FullBuildDir -replace '\\', '/'

    $cmdLine = "call `"$VcVars`" >nul && set `"PATH=$NinjaDir;$CompilerDir;%PATH%`" && cmake -S `"$RootCmake`" -B `"$BuildCmake`" -G Ninja -DCMAKE_CXX_COMPILER=`"$CompilerCmake`" -DCMAKE_BUILD_TYPE=$BuildType $ExtraArgsStr && cmake --build `"$BuildCmake`" -j"
    Write-Host "[golx] Building native Windows binary with LLVM Clang + Ninja -> $FullBuildDir"
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "Native Windows build failed with exit code $LASTEXITCODE."
    }
} else {
    Write-Host "[golx] Building native Windows binary with $Compiler -> $FullBuildDir"
    $cmakeArgs = @(
        "-S", $RootDir,
        "-B", $FullBuildDir
    ) + $GeneratorArgs + @(
        "-DCMAKE_CXX_COMPILER=$Compiler",
        "-DCMAKE_BUILD_TYPE=$BuildType"
    ) + $ExtraCmakeArgs

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE." }

    & cmake --build $FullBuildDir -j
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed with exit code $LASTEXITCODE." }
}

Write-Host "[golx] Build succeeded: $(Join-Path $FullBuildDir 'golx.exe')"
