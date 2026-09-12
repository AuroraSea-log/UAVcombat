from uavcombat import UAVCombatConfig, UAVCombatEnv
from uavcombat.policies import HeuristicPilot

cfg = UAVCombatConfig.thesis_default(seed=7)
env = UAVCombatEnv(cfg)
red = HeuristicPilot("red")
blue = HeuristicPilot("blue")
red.reset(cfg.seed)
blue.reset(cfg.seed)

obs, info = env.reset(seed=cfg.seed)
print("obs dim:", len(obs), "initial distance:", round(info["distance_m"], 1))
while not env.result.done:
    obs, reward, terminated, truncated, info = env.step(red.act(env), blue.act(env))
print("result:", info["winner"], info["reason"], "steps:", info["step"], "reward:", reward)
