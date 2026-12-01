"""sam_rules.py - hand-written ground-defence operators that decide from the operator's own observation and mask, so anything
they do, a trained operator can do too.  Torch tensors on any device.

  ambush   pop-up ambush: stay dark while no aircraft is placed (network, optical tracker or own radar) inside `radius_m`;
           then light up on it, fire inside the envelope with at most `salvo` own interceptors on one target, keep emitting
           while an interceptor still flies, and shut down for 10 s when an anti-radiation missile is inbound."""
import torch

from iface import SAM_ACT_BINS, SAM_OWN_DIM, SAM_ENT_DIM, SAM_VM_LAUNCH

N_AIR, NONE = 8, SAM_ACT_BINS[0] - 1
RADAR_OFF, RADAR_TRACK = 0, 2
SHUT_10S = 2
# ownship inputs
O_OFF, O_OWN_FLYING, O_ARM_IN, O_ALIVE = 0, 12, 28, 30
# aircraft inputs
E_VALID, E_RANGE, E_BEARING_ONLY, E_ENVELOPE, E_CURRENT, E_ON_IT = 0, 9, 21, 23, 24, 25
RANGE_SCALE_M = 80000.0


def ambush(obs, mask, radius_m=16000.0, salvo=2):
    """obs [..., SAM_OBS_DIM], mask [..., SAM_MASK_DIM] -> actions long [..., 4]: target, radar, launch, shutdown"""
    own = obs[..., :SAM_OWN_DIM]
    air = obs[..., SAM_OWN_DIM:SAM_OWN_DIM + N_AIR * SAM_ENT_DIM].unflatten(-1, (N_AIR, SAM_ENT_DIM))
    placed = (air[..., E_VALID] > 0.5) & (air[..., E_BEARING_ONLY] < 0.5) & (mask[..., :N_AIR] > 0)
    rng = air[..., E_RANGE] * RANGE_SCALE_M
    inside = placed & (rng < radius_m)
    flying = own[..., O_OWN_FLYING] > 0
    # an aircraft one of our interceptors is chasing stays a candidate wherever it is (it needs guidance); otherwise the
    # nearest one inside the radius, the one already being worked first
    chased = placed & (air[..., E_ON_IT] > 0) & flying.unsqueeze(-1)
    candidate = inside | chased
    score = rng - 1.0e6 * ((air[..., E_CURRENT] > 0.5) & candidate) - 1.0e5 * chased
    score = score.masked_fill(~candidate, float("inf"))
    best = score.argmin(-1)
    engage = candidate.any(-1)
    pick = lambda x: torch.gather(x, -1, best.unsqueeze(-1)).squeeze(-1)
    launch_legal = torch.gather(mask[..., SAM_VM_LAUNCH + 1:SAM_VM_LAUNCH + 1 + 2 * N_AIR:2], -1, best.unsqueeze(-1)).squeeze(-1) > 0
    fire = engage & launch_legal & pick(inside) & (pick(air[..., E_ENVELOPE]) > 0.5) & (pick(air[..., E_ON_IT]) * 4.0 < salvo - 0.5)
    arm = own[..., O_ARM_IN] > 0.5
    act = torch.zeros(*obs.shape[:-1], len(SAM_ACT_BINS), dtype=torch.long, device=obs.device)
    act[..., 0] = torch.where(engage & ~arm, best, torch.full_like(best, NONE))
    act[..., 1] = torch.where(engage & ~arm, RADAR_TRACK, RADAR_OFF)
    act[..., 2] = (fire & ~arm).long()
    act[..., 3] = torch.where(arm & (own[..., O_OFF] < 0.5), SHUT_10S, 0)
    dead = own[..., O_ALIVE] < 0.5
    act[dead] = torch.tensor([NONE, RADAR_OFF, 0, 0], device=obs.device)
    return act
