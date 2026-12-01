"""sam_policy.py - the ground-defence operator (core/include/viper_sam.h): models/operator_policy.py on the sites' interface,
about 300,000 weights by default, and its training-only critic, which sees the simulator's truth."""
import torch
import torch.nn as nn

from iface import (SAM_ACT_BINS, SAM_OWN_DIM, SAM_ENT_DIM, SAM_SLOTS, SAM_OBS_DIM, SAM_MASK_DIM, SAM_VM_TGT, SAM_VM_RADAR,
                   SAM_VM_LAUNCH, SAM_VM_SHUT, SAM_AGENTS, SAM_SCHEMA_HASH, PRIV_DIM, PRIVX_DIM)
from models import operator_policy
from models.operator_policy import Spec, OperatorPolicy, save_operator, load_operator

SPEC = Spec("sam", SAM_SCHEMA_HASH, SAM_OWN_DIM, SAM_ENT_DIM, SAM_SLOTS, SAM_ACT_BINS,
            (SAM_VM_TGT, SAM_VM_RADAR, SAM_VM_LAUNCH, SAM_VM_SHUT), (0, 0, 2, 0), SAM_MASK_DIM)
NB = len(SAM_ACT_BINS)
A_TGT, A_RADAR, A_LAUNCH, A_SHUT = range(NB)


class SamPolicy(OperatorPolicy):
    def __init__(self, **config):
        super().__init__(SPEC, **config)


def head_mask(b, mask, tgt):
    """bool [B, bins] of the legal choices of head b given the chosen target (mask uint8 [B, SAM_MASK_DIM])."""
    return operator_policy.head_mask(SPEC, b, mask, tgt)


class SamCritic(nn.Module):
    """training only: the site's observation, the privileged state of the flown aircraft and which site this is -> symlog value"""

    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(SAM_OBS_DIM + PRIV_DIM + PRIVX_DIM + SAM_AGENTS, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, priv, site):
        """obs [..., SAM_OBS_DIM], priv [..., PRIV_DIM + PRIVX_DIM], site one-hot [..., SAM_AGENTS] -> [...]"""
        return self.net(torch.cat([obs, priv, site], dim=-1)).squeeze(-1)


def save_sam(path, net, critic=None, **extra):
    save_operator(path, "sam", net, critic, **extra)


def load_sam(path, device="cpu"):
    return load_operator(path, "sam", SamPolicy, SAM_SCHEMA_HASH, device)
