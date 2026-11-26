# run_ablation.ps1 - run one rung of the pre-registered ladder (train/prereg.yaml): train every seed, then evaluate.
#   .\train\run_ablation.ps1 -Rung refs             # no training: re-measure v1, both floors and scripts, pin thresholds
#   .\train\run_ablation.ps1 -Rung rung0            # v1 baseline from commit 1752d82 in a git worktree (no BC)
#   .\train\run_ablation.ps1 -Rung rung1a -Seeds 5 -Minutes 30
param(
    [Parameter(Mandatory = $true)][ValidateSet("refs", "rung0", "rung1a", "rung1b", "rung2", "rung4")][string]$Rung,
    [int]$Seeds = 5,
    [double]$Minutes = 30,
    [string[]]$V1Checkpoints = @("train\checkpoints\honest_sead_ppo_v5_final.pt", "train\checkpoints\honest_sead_ppo_v5.pt")
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if ($Rung -ne "refs" -and (git status --porcelain train/prereg.yaml)) { throw "train/prereg.yaml has uncommitted changes: commit the pre-registration before training" }
$ck = Join-Path $root "train\checkpoints\ladder"
New-Item -ItemType Directory -Force $ck, build | Out-Null
$seedBase = [int]((Select-String -Path train\prereg.yaml -Pattern '^protocol_eval_seed_base:\s*(\d+)').Matches[0].Groups[1].Value)
$wt = Join-Path $root "build\v1_worktree"

function Initialize-V1 {
    if (-not (Test-Path $wt)) { git worktree add --detach $wt 1752d82; if ($LASTEXITCODE -ne 0) { throw "git worktree failed" } }
    python (Join-Path $root "tools\v1_instrument.py") $wt          # measurement-only outcome counts
    if ($LASTEXITCODE -ne 0) { throw "v1 instrumentation failed" }
    & (Join-Path $wt "bindings\cuda\build_env.ps1")
    Set-Location (Join-Path $wt "bindings\puffer")
    cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace --force'
    if ($LASTEXITCODE -ne 0) { throw "v1 extension build failed" }
    Set-Location $root
}

if ($Rung -eq "refs") {
    Initialize-V1
    $v1 = ($V1Checkpoints | ForEach-Object { (Resolve-Path $_).Path }) -join ','
    # the two files of one v1 training run are ONE seed: the final checkpoint is rung0, the best-eval one is listed beside it
    $parts = $v1 -split ','
    $arms = @("rung0=$($parts[0])", "rung0_floor=random", "rung0_script=scripted")
    if ($parts.Count -gt 1) { $arms += "rung0_best=$($parts[1])" }
    python train\eval_v1.py --root $wt --seed-base $seedBase --out build\rung0.json @arms
    if ($LASTEXITCODE -ne 0) { throw "v1 evaluation failed" }
    python train\eval_matrix.py floor=random script=scripted --out build\refs_v2.json
    if ($LASTEXITCODE -ne 0) { throw "v2 reference evaluation failed" }
    python train\make_refs.py build\rung0.json build\refs_v2.json
    if ($LASTEXITCODE -ne 0) { throw "make_refs failed" }
    return
}
$list = @()
if ($Rung -eq "rung0") {
    Initialize-V1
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
    python train\eval_v1.py --root $wt --seed-base $seedBase --out build\rung0.json "rung0=$($list -join ',')" rung0_floor=random rung0_script=scripted
    return
}
foreach ($s in 0..($Seeds - 1)) {
    $out = Join-Path $ck "${Rung}_s$s.pt"
    python train\train_gpu_ppo.py --config "train\configs\v2_$Rung.yaml" --seed $s --minutes $Minutes --out $out --log-jsonl "train\logs\${Rung}_s$s.jsonl"
    if ($LASTEXITCODE -ne 0) { throw "training failed (seed $s)" }
    $list += $out
}
$evalArgs = @("train\eval_matrix.py", "$Rung=$($list -join ',')", "floor=random", "script=scripted", "--out", "build\$Rung.json", "--prereg", "train\prereg.yaml", "--rung", $Rung)
$prior = @("build\rung0.json", "build\rung1a.json", "build\rung1b.json" | Where-Object { (Test-Path $_) -and $_ -ne "build\$Rung.json" })
if ($prior.Count) { $evalArgs += @("--load") + $prior }
python @evalArgs
