"""helo_policy.py - the helicopter pilot (core/include/viper_helo_env.h): models/operator_policy.py with the patch encoder
(342,214 weights by default, 23,584 of them reading the 11 x 11 patch) and its training-only critic."""
import torch
import torch.nn as nn

from iface import (HELO_ACT_BINS, HELO_OWN_DIM, HELO_ENT_DIM, HELO_SLOTS, HELO_OBS_DIM, HELO_MASK_DIM, HELO_VM_TGT, HELO_VM_FIRE,
                   HELO_SCHEMA_HASH, HELO_CHANNELS, HELO_PATCH, HELO_CONV1, HELO_CONV2, HELO_PATCH_FEAT)
from models.operator_policy import Spec, OperatorPolicy, save_operator, load_operator

SPEC = Spec("helo", HELO_SCHEMA_HASH, HELO_OWN_DIM, HELO_ENT_DIM, HELO_SLOTS, HELO_ACT_BINS,
            (HELO_VM_TGT, None, None, None, None, HELO_VM_FIRE), (0, 0, 0, 0, 0, 2), HELO_MASK_DIM,
            (HELO_CHANNELS, HELO_PATCH, HELO_CONV1, HELO_CONV2, HELO_PATCH_FEAT))
HELO_PRIV_DIM = 40                    # viper_helo_env.h VIPER_HELO_PRIV_DIM: what the critic sees beyond the observation


class HeloPolicy(OperatorPolicy):
    def __init__(self, ln_gru=True, **config):
        super().__init__(SPEC, ln_gru=ln_gru, **config)


class HeloCritic(nn.Module):
    """training only: the observation without the patch, and the true state of the air defence -> symlog value"""

    def __init__(self, width=256):
        super().__init__()
        self.base = HELO_OWN_DIM + HELO_SLOTS * HELO_ENT_DIM
        self.net = nn.Sequential(nn.Linear(self.base + HELO_PRIV_DIM, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, priv):
        return self.net(torch.cat([obs[..., :self.base], priv], dim=-1)).squeeze(-1)


def save_helo(path, net, critic=None, **extra):
    save_operator(path, "helo", net, critic, **extra)


def load_helo(path, device="cpu"):
    return load_operator(path, "helo", HeloPolicy, HELO_SCHEMA_HASH, device)


assert SPEC.obs_dim == HELO_OBS_DIM
