from __future__ import annotations

import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from typing import Sequence


@dataclass
class DCDQConfig:
    eta: float = 0.8
    window_size: int = 5
    deception_weight: float = 1.0
    temperature: float = 0.45


class DCDQSelector:
    """Near-optimal action filtering + sliding-window anti-occupancy selector.

    ``utility_q`` and ``deception_q`` can be Python sequences or outputs from
    PyTorch critics. The selector itself is dependency-free so it can also be
    used by the visualization layer.
    """

    def __init__(self, action_dim: int = 9, config: DCDQConfig | None = None, seed: int = 0):
        self.action_dim = action_dim
        self.cfg = config or DCDQConfig()
        self.rng = random.Random(seed)
        self.window = deque(maxlen=max(1, self.cfg.window_size))

    def near_optimal_actions(self, utility_q: Sequence[float]) -> list[int]:
        vals = [float(v) for v in utility_q]
        qmax, qmin = max(vals), min(vals)
        threshold = qmin + self.cfg.eta * (qmax - qmin)
        candidates = [i for i, q in enumerate(vals) if q >= threshold]
        return candidates or [max(range(len(vals)), key=vals.__getitem__)]

    def anti_reward(self, state_key, action: int) -> float:
        counts = Counter((s, a) for s, a in self.window)
        total = sum(1 for s, _ in self.window if s == state_key)
        if total <= 0:
            return 1.0
        occ = counts[(state_key, action)] / total
        return -occ

    def select(self, state_key, utility_q: Sequence[float], deception_q: Sequence[float] | None = None) -> int:
        candidates = self.near_optimal_actions(utility_q)
        deception_q = deception_q or [0.0] * self.action_dim
        scores = []
        for a in candidates:
            s = float(deception_q[a]) + self.cfg.deception_weight * self.anti_reward(state_key, a)
            scores.append(s)
        temp = max(1e-4, self.cfg.temperature)
        m = max(scores)
        weights = [math.exp((s - m) / temp) for s in scores]
        action = self.rng.choices(candidates, weights=weights, k=1)[0]
        self.window.append((state_key, action))
        return action
