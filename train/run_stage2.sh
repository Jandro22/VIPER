#!/bin/bash
# usage: run_stage2.sh <a2a|sead_cas>   BC warm-start from the scripted teacher, then 18 min PPO
cd "$(dirname "$0")/.."
n=$1
python train/bc_pretrain.py --transitions 2000000 --updates 1500 --scenario $n --level 2 --levels 0,1,2,3 \
  --init train/checkpoints/stage1_final.pt --out train/checkpoints/bc_$n.pt > train/runs/bc_$n.log 2>&1
python train/train_pufferl.py --config train/configs/stage2_$n.yaml --init train/checkpoints/bc_$n.pt \
  --critic-warmup-iters 10 --minutes 18 --out train/checkpoints/stage2_$n.pt > train/runs/stage2_$n.log 2>&1
