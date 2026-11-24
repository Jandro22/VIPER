#!/bin/bash
cd "$(dirname "$0")/.."
python train/bc_pretrain.py --fast-net --transitions 3000000 --updates 2500 --scenario traffic --level 3 --levels 0,1,2,3,4,5 --out train/checkpoints/bc_traffic_fast.pt > train/runs/bcf_traffic.log 2>&1
for n in a2a sead cas; do
python train/bc_pretrain.py --fast-net --transitions 2500000 --updates 2000 --scenario $n --level 2 --levels 0,1,2,3 --out train/checkpoints/bc_${n}_fast.pt > train/runs/bcf_$n.log 2>&1
done
