from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for PPO") from exc

from ..torch_models import ActorCritic


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    lr: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5


class PPOAgent:
    def __init__(self, obs_dim: int = 33, action_dim: int = 9, hidden: int = 128, config: PPOConfig | None = None, device: str = "cpu"):
        self.cfg = config or PPOConfig()
        self.device = torch.device(device)
        self.net = ActorCritic(obs_dim, action_dim, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        a, lp, v = self.net.act(x, deterministic=deterministic)
        return int(a[0].item()), float(lp[0].item()), float(v[0].item())

    @staticmethod
    def compute_gae(rewards, values, dones, last_value: float, gamma: float, lam: float):
        adv = [0.0] * len(rewards)
        gae = 0.0
        next_v = last_value
        for t in range(len(rewards) - 1, -1, -1):
            mask = 0.0 if dones[t] else 1.0
            delta = rewards[t] + gamma * next_v * mask - values[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
            next_v = values[t]
        returns = [adv[i] + values[i] for i in range(len(adv))]
        return adv, returns

    def update(self, batch: dict):
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        n = len(obs)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        updates = 0
        for _ in range(self.cfg.epochs):
            for idx in torch.randperm(n, device=self.device).split(self.cfg.minibatch_size):
                logits, values = self.net(obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions[idx])
                ratio = torch.exp(logp - old_logp[idx])
                s1 = ratio * adv[idx]
                s2 = torch.clamp(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio) * adv[idx]
                policy_loss = -torch.min(s1, s2).mean()
                value_loss = F.mse_loss(values, returns[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.opt.step()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                updates += 1
        if updates:
            for k in stats:
                stats[k] /= updates
        return stats
