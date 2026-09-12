from __future__ import annotations

"""PyTorch policy/value models used by the thesis-oriented experiment hooks.

This module is intentionally not imported by ``uavcombat.__init__`` so the
portable visualizer can run without PyTorch. Training code should import it
explicitly.
"""

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover - exercised only without torch
    raise RuntimeError("PyTorch is required for uavcombat.torch_models. Install: pip install torch") from exc


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 33, action_dim: int = 9, hidden: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, action_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs):
        z = self.backbone(obs)
        return self.actor(z), self.critic(z).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value


class ExperimentMLP(nn.Module):
    """Exact three-hidden-layer ReLU MLP from the Chapter 4/5 experiments."""

    def __init__(self, obs_dim: int, action_dim: int = 9, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, obs):
        return self.net(obs)


class OpponentClone(nn.Module):
    def __init__(self, obs_dim: int = 33, action_dim: int = 9, hidden: int = 128):
        super().__init__()
        self.model = MLP(obs_dim, action_dim, hidden)

    def forward(self, obs):
        return self.model(obs)

    def probabilities(self, obs):
        return torch.softmax(self.forward(obs), dim=-1)


class ValueNetwork(nn.Module):
    def __init__(self, obs_dim: int = 33, hidden: int = 128):
        super().__init__()
        self.model = MLP(obs_dim, 1, hidden)

    def forward(self, obs):
        return self.model(obs).squeeze(-1)
