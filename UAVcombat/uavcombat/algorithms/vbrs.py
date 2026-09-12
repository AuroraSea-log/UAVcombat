from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for VBRS") from exc

from ..torch_models import ValueNetwork


@dataclass
class VBRSConfig:
    gamma: float = 0.99
    main_lr: float = 3e-4
    aux_lr: float = 3e-4
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    ema_beta: float = 0.97
    confidence_scale: float = 3.0
    value_clip: float = 1.0


class VBRSShaper:
    """Dual-value reward shaping core from Chapter 4.

    Main value learns only terminal utility; its detached, normalized output is
    mixed into training reward. The auxiliary value fits that shaped reward.
    """

    def __init__(self, obs_dim: int = 33, hidden: int = 128, config: VBRSConfig | None = None, device: str = "cpu"):
        self.cfg = config or VBRSConfig()
        self.device = torch.device(device)
        self.main_value = ValueNetwork(obs_dim, hidden).to(self.device)
        self.aux_value = ValueNetwork(obs_dim, hidden).to(self.device)
        self.main_opt = torch.optim.Adam(self.main_value.parameters(), lr=self.cfg.main_lr)
        self.aux_opt = torch.optim.Adam(self.aux_value.parameters(), lr=self.cfg.aux_lr)
        self.loss_ema: float | None = None
        self.alpha = self.cfg.alpha_min

    def _update_confidence(self, loss: float) -> float:
        if self.loss_ema is None:
            self.loss_ema = loss
        else:
            self.loss_ema = self.cfg.ema_beta * self.loss_ema + (1.0 - self.cfg.ema_beta) * loss
        confidence = 1.0 / (1.0 + self.cfg.confidence_scale * max(0.0, self.loss_ema))
        target = self.cfg.alpha_min + (self.cfg.alpha_max - self.cfg.alpha_min) * confidence
        self.alpha = 0.9 * self.alpha + 0.1 * target
        return self.alpha

    def train_main_td(self, obs, rewards_terminal, next_obs, dones):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        no = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(rewards_terminal, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            target = r + self.cfg.gamma * (1.0 - d) * self.main_value(no)
        pred = self.main_value(o)
        loss = F.mse_loss(pred, target)
        self.main_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.main_opt.step()
        alpha = self._update_confidence(float(loss.item()))
        return float(loss.item()), alpha

    @torch.no_grad()
    def shaped_reward(self, obs, terminal_reward):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(terminal_reward, dtype=torch.float32, device=self.device)
        v = self.main_value(o).clamp(-self.cfg.value_clip, self.cfg.value_clip)
        return r + self.alpha * v

    def train_aux_td(self, obs, shaped_reward, next_obs, dones):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        no = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(shaped_reward, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            target = r + self.cfg.gamma * (1.0 - d) * self.aux_value(no)
        pred = self.aux_value(o)
        loss = F.mse_loss(pred, target)
        self.aux_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.aux_opt.step()
        return float(loss.item())
