"""bc_gpu.py - behaviour cloning / DAgger of the scripted tactician on the v2 interface (a thin front end of train_gpu_ppo.py:
same rollout, masks and sequence model, loss = -log pi(tactician action) with the student flying a growing share).
Legal only when student and script share the v2 observation (script-from-obs gate).
usage: python train/bc_gpu.py --scenario sead --minutes 5 --out train/checkpoints/bc.pt [any train_gpu_ppo.py flag]"""
import sys

from train_gpu_ppo import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--bc-iters" not in argv:
        argv += ["--bc-iters", "200"]
    main(argv + ["--bc-only", "1"])
