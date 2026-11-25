"""Legacy upgrade must give both soft routers a task gradient."""
import os
import sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'train'))
from models.entity_attention import ViperNet, sample_actions, evaluate_actions

torch.manual_seed(21)
path = os.path.join(os.path.dirname(__file__), '..', 'train', 'checkpoints', 'unified_gpu_v6.pt')
ck = torch.load(path, map_location='cpu', weights_only=False)
net = ViperNet.upgrade_from_state_dict(ck.get('model', ck))
obs = torch.randn(64, 289) * 0.2
obs[:, 65:].reshape(64, 16, 14)[:, :, 0] = 1.0
h = net.initial_state(64, torch.device('cpu'))
logits, _ = net.step(obs, h)
actions, old_logp, _ = sample_actions(logits.detach())
logp, _ = evaluate_actions(logits, actions)
ratio = (logp - old_logp).exp()
advantage = torch.randn_like(ratio)
loss = -torch.minimum(ratio * advantage, ratio.clamp(0.85, 1.15) * advantage).mean()
loss.backward()
for name, p in [('token', net.enc.token_router.weight), ('task', net.task_moe.router.weight)]:
    norm = p.grad.norm().item()
    print(f'{name} router gradient norm: {norm:.9g}')
    assert torch.isfinite(p.grad).all() and norm > 0, name
print('SYMMETRY GRADIENT: PASS')
