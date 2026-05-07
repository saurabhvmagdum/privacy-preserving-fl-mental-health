# ============================================================
# Master Experiment Runner - Full Grid (with Checkpoint/Resume)
# ============================================================
# Run ALL experiments for thesis/paper results.
# Estimated total time: 40-60 hours on RTX 5060 (8GB VRAM)
#
# CHECKPOINT: After each phase completes, progress is saved.
# If your laptop shuts down, just re-run the same command
# and it will SKIP completed phases automatically.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File experiments\run_all_experiments.ps1
#
# Run individual phases:
#   powershell -ExecutionPolicy Bypass -File experiments\run_all_experiments.ps1 -Phase 3
#   powershell -ExecutionPolicy Bypass -File experiments\run_all_experiments.ps1 -Phase 4
#
# Reset all checkpoints (start fresh):
#   powershell -ExecutionPolicy Bypass -File experiments\run_all_experiments.ps1 -Reset
# ============================================================

param(
    [int]$Phase = 0,   # 0 = run all phases
    [switch]$Reset     # Clear all checkpoints
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

# ---- Checkpoint helpers ----
$CkptDir  = Join-Path $ProjectRoot "experiments\results\checkpoints"
$CkptFile = Join-Path $CkptDir "master_progress.json"

function Get-CompletedPhases {
    if (Test-Path $CkptFile) {
        $data = Get-Content $CkptFile -Raw | ConvertFrom-Json
        return $data.completed_phases
    }
    return @()
}

function Save-PhaseComplete([string]$PhaseName) {
    if (-not (Test-Path $CkptDir)) { New-Item -Path $CkptDir -ItemType Directory -Force | Out-Null }
    $completed = @(Get-CompletedPhases)
    if ($completed -notcontains $PhaseName) { $completed += $PhaseName }
    @{ completed_phases = $completed; last_updated = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') } |
        ConvertTo-Json | Set-Content $CkptFile
    Write-Host "  [CHECKPOINT] Phase '$PhaseName' saved." -ForegroundColor DarkGreen
}

function Test-PhaseComplete([string]$PhaseName) {
    $completed = @(Get-CompletedPhases)
    return ($completed -contains $PhaseName)
}

# ---- Reset all checkpoints ----
if ($Reset) {
    Write-Host "Resetting ALL checkpoints..." -ForegroundColor Yellow
    if (Test-Path $CkptDir) {
        Remove-Item "$CkptDir\*" -Force -Recurse
        Write-Host "  All checkpoint files deleted." -ForegroundColor Green
    }
    Write-Host "Done. Re-run without -Reset to start experiments fresh." -ForegroundColor Green
    exit 0
}

# ---- Header ----
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " FULL EXPERIMENT GRID (with Checkpoint/Resume)" -ForegroundColor Cyan
Write-Host " Project: Privacy-Preserving FL for Mental Health" -ForegroundColor Cyan
Write-Host " GPU: NVIDIA RTX 5060 Laptop (8 GB)" -ForegroundColor Cyan
Write-Host " Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Show checkpoint status
$done = @(Get-CompletedPhases)
if ($done.Count -gt 0) {
    Write-Host "`n  Resuming! Already completed: $($done -join ', ')" -ForegroundColor Green
}

# ---- Phase 2: Smoke Test ----
if ($Phase -eq 0 -or $Phase -eq 2) {
    if (Test-PhaseComplete "phase2_smoke") {
        Write-Host "`n>>> PHASE 2: Smoke Test -- SKIP (already passed) <<<" -ForegroundColor Green
    } else {
        Write-Host "`n>>> PHASE 2: Smoke Test (CUDA) <<<" -ForegroundColor Yellow
        python run_experiment.py --max-samples 500 --rounds 2 --epsilon 2.0 --device cuda
        if ($LASTEXITCODE -ne 0) {
            Write-Host "SMOKE TEST FAILED! Aborting." -ForegroundColor Red
            exit 1
        }
        Save-PhaseComplete "phase2_smoke"
        Write-Host "Phase 2 PASSED" -ForegroundColor Green
    }
}

# ---- Phase 3A: Centralized Non-DP Baseline ----
if ($Phase -eq 0 -or $Phase -eq 3) {
    if (Test-PhaseComplete "phase3a_centralized") {
        Write-Host "`n>>> PHASE 3A: Centralized Baseline -- SKIP <<<" -ForegroundColor Green
    } else {
        Write-Host "`n>>> PHASE 3A: Centralized Non-DP Baseline (3 seeds, 3 epochs) <<<" -ForegroundColor Yellow
        python experiments/centralized_baseline.py --seeds 42 123 456 --device cuda --epochs 3
        Save-PhaseComplete "phase3a_centralized"
        Write-Host "Phase 3A done: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
    }
}

# ---- Phase 3B: FL Non-DP Baseline ----
if ($Phase -eq 0 -or $Phase -eq 3) {
    if (Test-PhaseComplete "phase3b_fl_nondp") {
        Write-Host "`n>>> PHASE 3B: FL Non-DP Baseline -- SKIP <<<" -ForegroundColor Green
    } else {
        Write-Host "`n>>> PHASE 3B: FL Non-DP Baseline (3 seeds, 3 rounds) <<<" -ForegroundColor Yellow
        python experiments/fl_non_dp_baseline.py --seeds 42 123 456 --device cuda --rounds 3
        Save-PhaseComplete "phase3b_fl_nondp"
        Write-Host "Phase 3B done: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
    }
}

# ---- Phase 4: Main DP-FL Sweep ----
if ($Phase -eq 0 -or $Phase -eq 4) {
    if (Test-PhaseComplete "phase4_dp_sweep") {
        Write-Host "`n>>> PHASE 4: DP-FL Sweep -- SKIP <<<" -ForegroundColor Green
    } else {
        Write-Host "`n>>> PHASE 4: Main DP-FL Sweep (eps=1,4,8 x 1 seeds x 3 rounds) <<<" -ForegroundColor Yellow
        Write-Host "    This is the LONGEST phase   " -ForegroundColor Yellow
        python experiments/epsilon_sweep.py --epsilons 1.0 4.0 8.0 --rounds 3 --seeds 42 --device cuda
        Save-PhaseComplete "phase4_dp_sweep"
        Write-Host "Phase 4 done: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
    }
}

# ---- Phase 5: Layer Freezing Ablation ----
if ($Phase -eq 0 -or $Phase -eq 5) {
    if (Test-PhaseComplete "phase5_ablation") {
        Write-Host "`n>>> PHASE 5: Layer Freezing Ablation -- SKIP <<<" -ForegroundColor Green
    } else {
        Write-Host "`n>>> PHASE 5: Layer Freezing Ablation (freeze=0,4,6 x eps=2,8 x 1 seeds) <<<" -ForegroundColor Yellow
        python experiments/ablation_freezing.py --freeze-layers-list 0 4 6 --epsilons 2.0 8.0 --seeds 42 --device cuda --rounds 5
        Save-PhaseComplete "phase5_ablation"
        Write-Host "Phase 5 done: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
    }
}

# ---- Phase 7: Generate Visualizations ----
if ($Phase -eq 0 -or $Phase -eq 7) {
    # Always re-run visualizations (they're fast and depend on latest results)
    Write-Host "`n>>> PHASE 7: Generating Visualizations <<<" -ForegroundColor Yellow
    $env:PYTHONIOENCODING='utf-8'
    python experiments/generate_visual_results.py
    Write-Host "Phase 7 done: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
}

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host " ALL EXPERIMENTS COMPLETE" -ForegroundColor Cyan
Write-Host " Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Cyan
Write-Host " Results:  experiments/results/" -ForegroundColor Cyan
Write-Host " Checkpoints: experiments/results/checkpoints/" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
