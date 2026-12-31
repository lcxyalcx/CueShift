$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    uv run --locked python setup_sky.py
    if ($LASTEXITCODE) { throw 'openSkydive setup failed' }
} finally {
    Pop-Location
}
