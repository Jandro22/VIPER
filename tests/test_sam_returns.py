"""test_sam_returns.py - which steps teach what in the ground-defence trainer (train/train_sam.py), on made-up numbers, CPU.
A destroyed site: no policy gradient from its later steps, its share of a later convoy loss still counted against its
earlier decisions, its later steps still teaching the critic; a slot with no site: nothing.
usage: python tests/test_sam_returns.py"""
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
from train_sam import site_returns, policy_loss, value_loss  # noqa: E402

fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}")


# 8 steps, one environment, three site slots: 0 destroyed at step 2, 1 survives, 2 empty.  At step 5 the convoy is hit
# (-0.5 to each of the two sites, living or not); the episode ends at step 6 and step 7 belongs to the next one.
T = 8
rew = torch.zeros(T, 1, 3)
rew[2, 0, 0] = -1.0
rew[5, 0, :2] = -0.5
rew[7, 0, :2] = 10.0                                    # the next episode: must not reach back across the end
over = torch.zeros(T, 1, 3); over[6] = 1.0
valid = torch.zeros(T, 1, 3); valid[:3, 0, 0] = 1.0; valid[:7, 0, 1] = 1.0; valid[7, 0, :2] = 1.0
member = torch.zeros(T, 1, 3); member[:, 0, :2] = 1.0
adv = site_returns(rew, torch.zeros(T, 1, 3), torch.zeros(1, 3), over, 1.0, 1.0)
check(abs(float(adv[0, 0, 0]) + 1.5) < 1e-6, f"the destroyed site's first decision carries its loss and its later convoy share ({float(adv[0, 0, 0]):+.2f})")
check(abs(float(adv[0, 0, 1]) + 0.5) < 1e-6, f"the survivor's carries the convoy share ({float(adv[0, 0, 1]):+.2f})")
check(float(adv[6, 0, 1]) == 0.0 and float(adv[7, 0, 1]) == 10.0, "nothing crosses the end of an episode")

logp = torch.zeros(T, 1, 3, requires_grad=True)
old = torch.zeros(T, 1, 3)
advantage = torch.randn(T, 1, 3) + 1.0
policy_loss(logp, old, advantage, valid, 0.2).backward()
dead = (member > 0) & (valid == 0)
check(bool((logp.grad[dead] == 0).all()) and bool((logp.grad[member == 0] == 0).all()) and bool((logp.grad[valid > 0] != 0).all()),
      f"policy gradient: {int((logp.grad != 0).sum())} living decisions, none from {int(dead.sum())} steps of a destroyed site or the empty slot")
value = torch.zeros(T, 1, 3, requires_grad=True)
value_loss(value, torch.ones(T, 1, 3), member).backward()
check(bool((value.grad[dead] != 0).all()) and bool((value.grad[member == 0] == 0).all()),
      "value gradient: the destroyed site's later steps teach the critic, the empty slot does not")
print("SAM RETURNS:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
