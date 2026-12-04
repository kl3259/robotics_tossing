param(
    [ValidateSet('video','test','verify','compose','report')]
    [string]$Stage='video'
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    switch ($Stage) {
        'video' { & $python -m kobe_throw.record --seeds 500000 --jitter 0 }
        'test' { & $python -m kobe_throw.search --mode test --num-envs 64 --jitter 1 --initial artifacts/kobe_throw/run_001/best.json }
        'verify' { & $python -m kobe_throw.verify }
        'compose' { & $python -m kobe_throw.compose }
        'report' { & $python -m kobe_throw.report }
    }
    if ($LASTEXITCODE -ne 0) { throw "Kobe full-task stage failed: $Stage" }
} finally { Pop-Location }
