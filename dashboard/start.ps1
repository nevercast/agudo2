param(
    [switch]$Rebuild,
    [switch]$Open,
    [int]$Port = 8787
)

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PyExe = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

$ArgsList = @((Join-Path $PSScriptRoot "run.py"), "--port", "$Port")
if ($Rebuild) { $ArgsList += "--rebuild" }
if ($Open) { $ArgsList += "--open" }

Push-Location $RepoRoot
try {
    & $PyExe @ArgsList
} finally {
    Pop-Location
}
