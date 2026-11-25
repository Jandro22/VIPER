"""scripted_eval.py - the scripted tactician and the random-masked floor under the evaluation protocol.
usage: python train/scripted_eval.py [--scenarios sead cas] [--n 500]   (any eval_matrix.py flag)"""
import sys

from eval_matrix import main

if __name__ == "__main__":
    sys.argv[1:1] = ["tactician=scripted", "floor=random"]
    main()
