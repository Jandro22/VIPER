# run_ablation.ps1 - run one rung of the pre-registered ladder (train/prereg.yaml): train, then evaluate.
#   .\train\run_ablation.ps1 -Rung refs             # no training: re-measure v1, both floors and scripts, pin thresholds
#   .\train\run_ablation.ps1 -Rung rung0            # v1 baseline from commit 1752d82 in a git worktree (no BC)
#   .\train\run_ablation.ps1 -Rung rung1b -Dev      # development check: 1 seed, short schedule, early stop (amendment 4)
#   .\train\run_ablation.ps1 -Rung unified          # release benchmark of the final model: 5 seeds, protocol evaluation
# A -Dev run is NOT a gate result: it flies development seeds, evaluates no gate and writes under build\dev.
param(
    [Parameter(Mandatory = $true)][ValidateSet("refs", "rung0", "rung1a", "rung1b", "rung2", "rung4", "unified")][string]$Rung,
    [switch]$Dev,
    [int]$Seeds = 0,                  # default: 5, or 1 with -Dev
    [long]$Decisions = 0,             # training budget per seed; default: the amendment-4 budget (release or development)
    [int]$Episodes = 500,             # development evaluation episodes per cell
    [double]$Minutes = 60,            # safety cap per seed (rung0: the training time itself)
    [string[]]$V1Checkpoints = @("train\checkpoints\honest_sead_ppo_v5_final.pt", "train\checkpoints\honest_sead_ppo_v5.pt")
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if ($Rung -ne "refs" -and (git status --porcelain train/prereg.yaml)) { throw "train/prereg.yaml has uncommitted changes: commit the pre-registration before training" }
if ($Dev -and $Rung -in @("refs", "rung0")) { throw "-Dev applies to the v2 rungs" }
function Get-Pinned([string]$key) { [long]((Select-String -Path train\prereg.yaml -Pattern "^${key}:\s*(\d+)").Matches[0].Groups[1].Value) }
$ck = Join-Path $root $(if ($Dev) { "train\checkpoints\dev" } else { "train\checkpoints\ladder" })
$results = $(if ($Dev) { "build\dev" } else { "build" })
New-Item -ItemType Directory -Force $ck, $results | Out-Null
$seedBase = Get-Pinned "protocol_eval_seed_base"
$wt = Join-Path $root "build\v1_worktree"
if ($Seeds -le 0) { $Seeds = $(if ($Dev) { 1 } else { 5 }) }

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

# ---- training budget (amendment 4): a fixed number of decisions per seed, never wall-clock time ---------------------------
$config = "train\configs\v2_$Rung.yaml"
if ($Dev) {
    if ($Decisions -le 0) { $Decisions = Get-Pinned "protocol_dev_decisions" }
    $schedule = @("--eval-every", "5", "--eval-envs", "400", "--patience", "3", "--critic-pretrain-iters", "3")
    if (Select-String -Path $config -Pattern '^bc_iters:' -Quiet) { $schedule += @("--bc-iters", "8", "--teacher-decay-iters", "50") }
} elseif ($Rung -eq "rung1a") {                  # as run before amendment 4: 300 iterations, evaluation every 25
    if ($Decisions -le 0) { $Decisions = 39321600 }
    $schedule = @()
} else {
    if ($Decisions -le 0) { $Decisions = Get-Pinned "protocol_release_decisions" }
    $schedule = @("--eval-every", "20")
}
foreach ($s in 0..($Seeds - 1)) {
    $out = Join-Path $ck "${Rung}_s$s.pt"
    $log = $(if ($Dev) { "train\logs\dev_${Rung}_s$s.jsonl" } else { "train\logs\${Rung}_s$s.jsonl" })
    python train\train_gpu_ppo.py --config $config --seed $s --minutes $Minutes --total-steps $Decisions @schedule --out $out --log-jsonl $log
    if ($LASTEXITCODE -ne 0) { throw "training failed (seed $s)" }
    $list += $out
}
if ($Dev) {
    $cells = @{ rung1a = @("sead"); rung1b = @("sead"); rung2 = @("sead", "mixed"); rung4 = @("bvr", "wvr")
                unified = @("traffic", "sead", "cas", "bvr", "wvr", "mixed") }[$Rung]
    Write-Host "DEVELOPMENT CHECK ($Seeds seed(s), $Episodes episodes per cell, development seeds, DR 1): not a gate result"
    python train\eval_matrix.py "$Rung=$($list -join ',')" script=scripted --scenarios @cells --dr 1 --n $Episodes `
        --seed-base (Get-Pinned "protocol_dev_seed_base") --out "$results\$Rung.json"
    return
}
$evalArgs = @("train\eval_matrix.py", "$Rung=$($list -join ',')", "floor=random", "script=scripted", "--out", "build\$Rung.json", "--prereg", "train\prereg.yaml", "--rung", $Rung)
$prior = @("build\rung0.json", "build\rung1a.json", "build\rung1b.json" | Where-Object { (Test-Path $_) -and $_ -ne "build\$Rung.json" })
if ($prior.Count) { $evalArgs += @("--load") + $prior }
python @evalArgs
