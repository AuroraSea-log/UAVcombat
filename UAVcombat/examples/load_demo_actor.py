import torch
from uavcombat import UAVCombatConfig, UAVCombatEnv
from uavcombat.torch_models import ActorCritic

ckpt = torch.load("models/strategies/demo_actor.pt", map_location="cpu", weights_only=False)
net = ActorCritic(ckpt["obs_dim"], ckpt["action_dim"], ckpt["hidden"])
net.load_state_dict(ckpt["state_dict"])
net.eval()
env = UAVCombatEnv(UAVCombatConfig.thesis_default(seed=9))
obs, _ = env.reset()
with torch.no_grad():
    logits, value = net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
print("action:", int(logits.argmax(-1).item()), "value:", float(value.item()))
