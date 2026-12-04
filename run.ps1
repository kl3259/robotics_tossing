param(
    [ValidateSet('demo','replay','collect','train','evaluate','video','export','validate','ppo-train','ppo-evaluate','ppo-video','ppo-plot','ppo-validate')]
    [string]$Mode='video',
    [int]$Episodes=10,
    [int]$SeedStart=1000,
    [int]$Iterations=80,
    [int]$NumEnvs=128,
    [string]$RunDir='artifacts/ppo/run_001',
    [string]$LeRobotPython=(Join-Path $env:USERPROFILE 'miniconda3\envs\lerobot\python.exe')
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $simPython=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $simPython)) { throw 'Run setup.ps1 first.' }
    switch ($Mode) {
        'demo' { & $simPython record_demo.py }
        'replay' { & $simPython replay_demo.py }
        'collect' { & $simPython collect_demos.py }
        'train' { & $simPython train_bc.py }
        'evaluate' { & $simPython evaluate_bc.py --episodes $Episodes --seed-start $SeedStart }
        'video' { & $simPython evaluate_bc.py --video --episodes 1 --seed-start $SeedStart }
        'export' { & $LeRobotPython export_lerobot.py }
        'validate' { & $simPython validate_demo.py }
        'ppo-train' { & $simPython train_ppo.py --iterations $Iterations --num-envs $NumEnvs --out $RunDir }
        'ppo-evaluate' { & $simPython evaluate_ppo.py --checkpoint "$RunDir/best.pt" --episodes $Episodes --num-envs $NumEnvs --seed-start $SeedStart --baseline }
        'ppo-video' { & $simPython record_ppo.py --checkpoint "$RunDir/best.pt" --seeds $SeedStart }
        'ppo-plot' { & $simPython plot_ppo.py --run $RunDir }
        'ppo-validate' { & $simPython validate_ppo.py }
    }
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" }
} finally { Pop-Location }
