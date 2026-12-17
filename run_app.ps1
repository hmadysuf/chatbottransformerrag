$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$python = Join-Path $projectRoot '.venv-win\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw 'Environment Windows belum tersedia. Jalankan: py -3.12 -m venv .venv-win; .\.venv-win\Scripts\python.exe -m pip install -r requirements.txt'
}

& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
