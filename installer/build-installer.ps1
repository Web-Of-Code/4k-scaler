# -Cpu: builds 4kscaler-cpu-setup.exe from dist-cpukscaler\ (run build.ps1 -Cpu first)
# Builds installer\Output\4kscaler-setup.exe (+ .bin slices) from dist\4kscaler\
param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$dist = if ($Cpu) { "dist-cpu" } else { "dist" }
if (-not (Test-Path "$root\$dist\4kscaler\4kscaler.exe")) { throw "$dist\4kscaler missing; run build.ps1 first" }
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { $c = Get-Command ISCC -ErrorAction SilentlyContinue; if ($c) { $iscc = $c.Source } }
if (-not $iscc) { throw "ISCC.exe not found; winget install JRSoftware.InnoSetup" }
$sw = [Diagnostics.Stopwatch]::StartNew()
$defs = @(if ($Cpu) { "/DCPU=1" })
& $iscc @defs "$PSScriptRoot\4kscaler.iss"
if ($LASTEXITCODE) { throw "ISCC failed ($LASTEXITCODE)" }
"Compiled in {0:n0} s" -f $sw.Elapsed.TotalSeconds
Get-ChildItem "$PSScriptRoot\Output" | Select-Object Name, @{n='MB';e={[int]($_.Length/1MB)}}
