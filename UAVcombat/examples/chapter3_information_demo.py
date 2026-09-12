"""Small ABC-EM information-model smoke demo, not a full paper-scale run."""
from uavcombat import UAVCombatConfig, UAVCombatEnv
from uavcombat.algorithms.abc_em import ABCEMInformationModel
from uavcombat.policies import HeuristicPilot

cfg = UAVCombatConfig.thesis_default(seed=0)
env = UAVCombatEnv(cfg)
blue = HeuristicPilot("blue")
blue.reset(0)
model = ABCEMInformationModel()
obs_buf, act_buf = [], []
for _ in range(128):
    obs = env.observation33()
    blue_action = blue.act(env)
    obs_buf.append(obs)
    act_buf.append(blue_action)
    env.step(0, blue_action)
    if env.result.done:
        env.reset(seed=cfg.seed + 1)
loss = model.fit_clone(obs_buf, act_buf, epochs=4)
print("clone loss:", round(loss, 4), "information score:", round(model.score(obs_buf[-1]), 4))
