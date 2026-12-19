param([switch]$ReuseEngine)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!$ReuseEngine) {
    & "$PSScriptRoot/../scripts/build.ps1"
    Copy-Item "$PSScriptRoot/../build_win/golx.exe" .
}
Copy-Item "$PSScriptRoot/../LICENSE" golx-LICENSE.txt
if (!(Test-Path golx.exe)) { throw 'Missing golx.exe' }
$previous = $env:GOL_DESKTOP_PROGRESS
try {
    $env:GOL_DESKTOP_PROGRESS = '1'
    $probe = & ./golx.exe rule-info --rule B3/S23 2>&1
    if ($LASTEXITCODE -or !($probe -match '^@golx rule 3 ') -or !($probe -match '^@lut [01]{512}$')) {
        throw 'Rebuild golx from this checkout.'
    }
} finally {
    $env:GOL_DESKTOP_PROGRESS = $previous
}
$out = 'bin/v0.4.4'
dotnet publish GolDesktop.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -o $out
if ($LASTEXITCODE) { throw 'Publish failed' }
Compress-Archive -Path $out/GolDesktop.exe,$out/golx.exe,$out/example.json,$out/golx-LICENSE.txt,$out/glider.rle -DestinationPath bin/GolDesktop-win-x64.zip -Force
