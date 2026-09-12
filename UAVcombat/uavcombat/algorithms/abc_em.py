from __future__ import annotations

import copy
import math
from collections import defaultdict

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for ABC-EM") from exc

from ..torch_models import OpponentClone


class ABCEMInformationModel:
    """Core information-value components described in Chapter 3.

    It implements predictive entropy, adjacent-clone learning progress, and a
    visit-count bonus. The active policy optimizer can be PPO/SAC or any caller
    that consumes ``score(obs, state_key)`` as an exploration reward.
    """

    def __init__(self, obs_dim: int = 33, action_dim: int = 9, hidden: int = 128, lr: float = 1e-3, gate_scale: float = 8.0, count_coef: float = 0.12, device: str = "cpu"):
        self.device = torch.device(device)
        self.clone = OpponentClone(obs_dim, action_dim, hidden).to(self.device)
        self.previous = copy.deepcopy(self.clone).eval()
        self.opt = torch.optim.Adam(self.clone.parameters(), lr=lr)
        self.gate_scale = gate_scale
        self.count_coef = count_coef
        self.counts = defaultdict(int)

    @torch.no_grad()
    def components(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        p = torch.softmax(self.clone(x), dim=-1).clamp_min(1e-9)
        q = torch.softmax(self.previous(x), dim=-1).clamp_min(1e-9)
        entropy = -(p * p.log()).sum(-1)
        progress = (p * (p.log() - q.log())).sum(-1)  # KL(current || previous)
        gate = 1.0 - torch.exp(-self.gate_scale * progress.clamp_min(0.0))
        gated_entropy = entropy * gate
        return entropy, progress, gated_entropy

    def score(self, obs, state_key=None) -> float:
        with torch.no_grad():
            _, _, ge = self.components(obs)
        if state_key is None:
            state_key = tuple(round(float(x), 1) for x in obs[:12])
        self.counts[state_key] += 1
        bonus = self.count_coef / math.sqrt(self.counts[state_key])
        return float(ge.reshape(-1)[0].item()) + bonus

    def fit_clone(self, obs_batch, action_batch, epochs: int = 8, batch_size: int = 256):
        self.previous = copy.deepcopy(self.clone).eval()
        x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(action_batch, dtype=torch.long, device=self.device)
        losses = []
        n = len(x)
        if n == 0:
            return 0.0
        self.clone.train()
        for _ in range(epochs):
            for idx in torch.randperm(n, device=self.device).split(batch_size):
                loss = F.cross_entropy(self.clone(x[idx]), y[idx])
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                losses.append(float(loss.item()))
        return sum(losses) / max(1, len(losses))
