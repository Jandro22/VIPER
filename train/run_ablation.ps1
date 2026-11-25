# run_ablation.ps1 - run one rung of the pre-registered ladder (train/prereg.yaml): train every seed, then evaluate.
#   .\train\run_ablation.ps1 -Rung rung0            # v1 baseline from commit 1752d82 in a git worktree (no BC)
#   .\train\run_ablation.ps1 -Rung rung1a -Seeds 5 -Minutes 30
param(
    [Parameter(Mandatory = $true)][ValidateSet("rung0", "rung1a", "rung1b", "rung2", "rung4")][string]$Rung,
    [int]$Seeds = 5,
    [double]$Minutes = 30
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (git status --porcelain train/prereg.yaml) { throw "train/prereg.yaml has uncommitted changes: commit the pre-registration before training" }
$ck = Join-Path $root "train\checkpoints\ladder"
New-Item -ItemType Directory -Force $ck, build | Out-Null
$list = @()
if ($Rung -eq "rung0") {
    $wt = Join-Path $root "build\v1_worktree"
    if (-not (Test-Path $wt)) { git worktree add $wt 1752d82 }
    if ($LASTEXITCODE -ne 0) { throw "git worktree failed" }
    & (Join-Path $wt "bindings\cuda\build_env.ps1")
    Set-Location (Join-Path $wt "bindings\puffer")
    cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace --force'
    Set-Location $wt
    foreach ($s in 0..($Seeds - 1)) {
        $cfg = Join-Path $wt "train\configs\rung0_s$s.yaml"
        (Get-Content train\configs\honest_sead_v5.yaml) -replace '^seed:.*', "seed: $s" | Set-Content $cfg -Encoding ascii
        $out = Join-Path $ck "rung0_s$s.pt"
        python train\train_gpu_ppo.py --config $cfg --envs 4096 --horizon 32 --minutes $Minutes --dr-start 1.0 --dr-end 1.0 --dr0-frac 0.3 --no-plr --critic-mc-pretrain-secs 60 --snp-every 0 --eval-every 60 --eval-episodes 512 --out $out
        if ($LASTEXITCODE -ne 0) { throw "v1 training failed (seed $s)" }
        $list += $out
    }
    Set-Location $root
    python train\eval_v1.py --root $wt --arm rung0 @list --out build\rung0.json
    return
}
foreach ($s in 0..($Seeds - 1)) {
    $out = Join-Path $ck "${Rung}_s$s.pt"
    python train\train_gpu_ppo.py --config "train\configs\v2_$Rung.yaml" --seed $s --minutes $Minutes --out $out --log-jsonl "train\logs\${Rung}_s$s.jsonl"
    if ($LASTEXITCODE -ne 0) { throw "training failed (seed $s)" }
    $list += $out
}
$evalArgs = @("train\eval_matrix.py", "$Rung=$($list -join ',')", "--out", "build\$Rung.json", "--prereg", "train\prereg.yaml", "--rung", $Rung)
if (Test-Path build\rung0.json) { $evalArgs += @("--load", "build\rung0.json", "--baseline", "rung0") }
python @evalArgs
