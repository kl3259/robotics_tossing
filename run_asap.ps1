param(
    [ValidateSet('all','retarget','pretrain','collect','delta','finetune','evaluate','video','verify','report')]
    [string]$Stage='video',
    [int]$NumEnvs=64,
    [int]$Iterations=60,
    [string]$RunDir='artifacts/asap/run_001'
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Run setup.ps1 first.' }
    if ($Stage -eq 'all' -and (Test-Path -LiteralPath $RunDir)) {
        throw 'Choose a new -RunDir for a new complete training run; existing experiment is preserved.'
    }
    $stages=if ($Stage -eq 'all') { @('pretrain','collect','delta','finetune','evaluate','video','verify','report') } else { @($Stage) }
    foreach ($step in $stages) {
        if ($step -in @('pretrain','delta','finetune') -and (Test-Path -LiteralPath (Join-Path $RunDir ($step+'_best.pt')))) {
            throw 'This training stage already has a checkpoint. Select a new -RunDir.'
        }
        switch ($step) {
            'retarget' { & $python -m asap_so101.retarget }
            'video' { & $python -m asap_so101.record --out $RunDir }
            'verify' { & $python -m asap_so101.verify --out $RunDir }
            'report' { & $python -m asap_so101.report --out $RunDir }
            'evaluate' { & $python -m asap_so101.experiment --stage evaluate --num-envs 256 --out $RunDir }
            default { & $python -m asap_so101.experiment --stage $step --num-envs $NumEnvs --iterations $Iterations --out $RunDir }
        }
        if ($LASTEXITCODE -ne 0) { throw "ASAP stage failed: $step" }
        $required=switch ($step) {
            'pretrain' {'pretrain_last.pt'}
            'collect' {'calibration_test.npz'}
            'delta' {'delta_validation.json'}
            'finetune' {'frozen_delta_audit.json'}
            'evaluate' {'delta_test.json'}
            'video' {'demos/ASAP_SO101_Kobe_comparison.mp4'}
            'verify' {'verification.json'}
            'report' {'RESULTS.json'}
        }
        if ($required -and -not (Test-Path -LiteralPath (Join-Path $RunDir $required))) { throw "Missing output for stage $step : $required" }
    }
} finally { Pop-Location }
