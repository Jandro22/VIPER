#!/bin/bash
cd "$(dirname "$0")/.."
python train/train_pufferl.py --config train/configs/stage2_a2a.yaml --init train/checkpoints/bc_a2a_v2.pt --critic-warmup-iters 10 --minutes 18 --out train/checkpoints/stage2_a2a_ppo.pt > train/runs/ppo_a2a.log 2>&1
python train/train_pufferl.py --config train/configs/stage2_sead.yaml --init train/checkpoints/bc_sead_cas_v2.pt --critic-warmup-iters 10 --minutes 15 --out train/checkpoints/stage2_sead_ppo.pt > train/runs/ppo_sead.log 2>&1
python train/train_pufferl.py --config train/configs/stage2_cas.yaml --init train/checkpoints/bc_cas_v3.pt --critic-warmup-iters 10 --minutes 15 --out train/checkpoints/stage2_cas_ppo.pt > train/runs/ppo_cas.log 2>&1
