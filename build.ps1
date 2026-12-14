# Build the frozen app. Run from repo root: powershell -File build.ps1 [-Cpu]
#   default: dist\4kscaler\      (venv, torch CUDA wheels)
#   -Cpu:    dist-cpu\4kscaler\  (venv-cpu, torch CPU wheels; much smaller, no GPU support)
param([switch]$Cpu)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build\bin | Out-Null
foreach ($t in "ffmpeg", "ffprobe") {
    $src = (Get-Command $t -ErrorAction Stop).Source
    Copy-Item $src "build\bin\$t.exe" -Force
}
if ($Cpu) { $py = "venv-cpu\Scripts\python"; $dist = "dist-cpu"; $work = "build\work-cpu" }
else      { $py = "venv\Scripts\python";     $dist = "dist";     $work = "build\work" }
& $py -m PyInstaller 4kscaler.spec --noconfirm --workpath $work --distpath $dist
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Built $dist\4kscaler\4kscaler.exe"
