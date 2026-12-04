param([string]$BootstrapPython='python')
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path work,artifacts,assets\robots | Out-Null
    $uv=Join-Path $PSScriptRoot 'work\bootstrap\bin\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        & $BootstrapPython -m pip install --target work\bootstrap uv==0.13.5
        if ($LASTEXITCODE -ne 0) { throw 'Bootstrap failed' }
    }
    $env:UV_CACHE_DIR=Join-Path $PSScriptRoot 'work\uv-cache'
    $env:UV_PYTHON_INSTALL_DIR=Join-Path $PSScriptRoot 'work\python'
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        & $uv venv --python 3.11 .venv
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
    }
    & $uv pip install --python .venv\Scripts\python.exe torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
    Set-Content -LiteralPath work\build-constraints.txt -Value 'setuptools<81'
    & $uv pip install --python .venv\Scripts\python.exe -r requirements-sim.txt --constraint requirements-lock.txt --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --build-constraint work\build-constraints.txt
    if ($LASTEXITCODE -ne 0) { throw 'Isaac installation failed' }
    $leisaac=Join-Path $PSScriptRoot 'third_party\leisaac'
    if (-not (Test-Path -LiteralPath $leisaac)) {
        git clone https://github.com/LightwheelAI/leisaac.git $leisaac
        if ($LASTEXITCODE -ne 0) { throw 'LeIsaac clone failed' }
        git -C $leisaac checkout 24d3bcd3f1e4585740fc79921782c41617237812
        if ($LASTEXITCODE -ne 0) { throw 'LeIsaac revision checkout failed' }
    }
    & $uv pip install --python .venv\Scripts\python.exe -e (Join-Path $leisaac 'source\leisaac')
    if ($LASTEXITCODE -ne 0) { throw 'LeIsaac installation failed' }
    $asset=Join-Path $PSScriptRoot 'assets\robots\so101_follower.usd'
    if (-not (Test-Path -LiteralPath $asset)) {
        Invoke-WebRequest -Uri 'https://huggingface.co/LightwheelAI/leisaac_env/resolve/main/assets/robots/so101_follower.usd' -OutFile $asset
    }
    $expected='64a877c3b82cdc4a48ab8a1f321a2dd3ef7c55d4b10bce222b58c530d978ae58'
    if ((Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash.ToLower() -ne $expected) { throw 'SO101 asset hash mismatch' }
    & .\.venv\Scripts\python.exe inspect_geometry.py
    if ($LASTEXITCODE -ne 0) { throw 'Geometry inspection failed' }
} finally { Pop-Location }
