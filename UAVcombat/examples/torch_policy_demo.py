"""Minimal PyTorch integration example for the 33-D / 9-action interface."""
import torch

from uavcombat import UAVCombatConfig, UAVCombatEnv
from uavcombat.torch_models import ActorCritic

cfg = UAVCombatConfig.thesis_default(seed=3)
env = UAVCombatEnv(cfg)
obs, _ = env.reset()
net = ActorCritic(obs_dim=33, action_dim=9, hidden=128)
with torch.no_grad():
    logits, value = net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
print("logits shape:", tuple(logits.shape), "value shape:", tuple(value.shape), "action:", int(logits.argmax(-1).item()))
