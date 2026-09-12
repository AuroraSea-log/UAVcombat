from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .env import UAVCombatEnv, UAVState
from .geometry import distance, signed_bearing_error, wrap_angle


def action_from_components(accel: int, turn: int) -> int:
    # accel: -1,0,+1; turn: -1 right, 0, +1 left
    mapping = {
        (0, 0): 0,
        (0, 1): 1,
        (0, -1): 2,
        (1, 0): 3,
        (-1, 0): 4,
        (1, 1): 5,
        (-1, 1): 6,
        (1, -1): 7,
        (-1, -1): 8,
    }
    return mapping[(accel, turn)]


@dataclass
class HeuristicPilot:
    role: str = "red"
    aggressiveness: float = 0.7
    evasiveness: float = 0.7
    noise: float = 0.04
    rng: random.Random | None = None

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed + (101 if self.role == "blue" else 17))

    def act(self, env: UAVCombatEnv) -> int:
        me = env.red if self.role == "red" else env.blue
        foe = env.blue if self.role == "red" else env.red
        my_lock = env.red_lock if self.role == "red" else env.blue_lock
        foe_lock = env.blue_lock if self.role == "red" else env.red_lock
        if self.rng is None:
            self.reset(env.config.seed)

        turn_error = signed_bearing_error(me.x, me.y, me.heading, foe.x, foe.y)
        d = distance(me.x, me.y, foe.x, foe.y)

        # Defensive break turn when the opponent is close to a lock.
        if foe_lock >= max(1, env.config.lock_steps_required - 1) and self.evasiveness > 0.35:
            away = wrap_angle(math.atan2(me.y - foe.y, me.x - foe.x) - me.heading)
            turn_error = away + (math.pi / 2.2 if away >= 0 else -math.pi / 2.2)

        # Obstacle avoidance: if an obstacle is close and roughly ahead, bias the turn away.
        for obs in env.obstacles:
            od = distance(me.x, me.y, obs.x, obs.y) - obs.radius
            if od < 260.0:
                err = signed_bearing_error(me.x, me.y, me.heading, obs.x, obs.y)
                if abs(err) < math.radians(65):
                    turn_error += -math.copysign(math.radians(100), err if abs(err) > 1e-4 else 1.0)
                    break

        turn = 0
        threshold = math.radians(5.0 + 8.0 * (1.0 - self.aggressiveness))
        if turn_error > threshold:
            turn = 1
        elif turn_error < -threshold:
            turn = -1

        accel = 0
        desired = 0.82 * env.config.attack_range_m
        if d > desired * 1.35 and me.speed < env.config.max_speed_mps * 0.86:
            accel = 1
        elif d < desired * 0.7 and me.speed > env.config.min_speed_mps * 1.7:
            accel = -1
        elif my_lock > 0 and me.speed > 125.0:
            accel = -1

        if self.rng.random() < self.noise:
            return self.rng.randrange(9)
        return action_from_components(accel, turn)


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, env: UAVCombatEnv) -> int:
        return self.rng.randrange(9)


class TorchPolicy:
    """Load common PyTorch checkpoint shapes used by this project.

    Supports the legacy ActorCritic and explicit experiment MLP checkpoints.
    Experiment observations are constructed per side, and action IDs are mapped
    only at the UI boundary. Invalid outputs fail before a policy is installed.
    """

    def __init__(self, path: str | Path, name: str | None = None, role: str = "red"):
        self.path = str(path)
        self.name = name or Path(path).stem
        if role not in {"red", "blue"}:
            raise ValueError("role must be red or blue")
        self.role = role
        self.net: Any = None
        self._torch: Any = None
        self.experiment_format = False
        self.experiment_slots = 0
        self.experiment_source = {}
        self.obs_dim = UAVCombatEnv.observation_dim
        self._load()

    def _load(self) -> None:
        try:
            import torch
        except Exception as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("导入 .pt 策略需要安装 PyTorch") from exc
        self._torch = torch
        try:
            checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
        except Exception:
            # TorchScript archives are not ordinary pickle checkpoints.
            try:
                self.net = torch.jit.load(self.path, map_location="cpu")
                self.net.eval()
                return
            except Exception as exc:
                raise ValueError("无法读取策略文件：请确认它是有效的 .pt 文件") from exc
        if isinstance(checkpoint, dict) and checkpoint.get("importable") is False:
            raise ValueError("这是辅助 Q 网络，不是独立策略；缺少专家效用网络和部署控制器状态")
        if isinstance(checkpoint, dict) and "attack_policy_state_dicts" in checkpoint:
            raise ValueError("这是包含多个策略的实验检查点，请导入提取文件夹中的单策略 .pt")
        if isinstance(checkpoint, torch.nn.Module):
            self.net = checkpoint
        elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), torch.nn.Module):
            self.net = checkpoint["model"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            from .torch_models import ActorCritic, ExperimentMLP

            state_dict = checkpoint["state_dict"]
            self.experiment_format = checkpoint.get("format") == "uav_infocombat_2d_experiment_mlp"
            if "net.0.weight" in state_dict and not self.experiment_format:
                raise ValueError("实验 MLP 缺少观测/动作格式标记，请先用提取脚本导出")
            first_key = "net.0.weight" if self.experiment_format else "backbone.0.weight"
            last_key = "net.6.weight" if self.experiment_format else "actor.weight"
            first, last = state_dict[first_key], state_dict[last_key]
            obs_dim = int(checkpoint.get("obs_dim", first.shape[1]))
            action_dim = int(checkpoint.get("action_dim", last.shape[0]))
            hidden = int(checkpoint.get("hidden", first.shape[0]))
            if action_dim != 9:
                raise ValueError("策略必须输出 9 个动作分数")
            self.obs_dim = obs_dim
            if self.experiment_format:
                if obs_dim < 23 or (obs_dim - 23) % 5 or obs_dim > 143:
                    raise ValueError("实验观测维度必须是 23 + 5 × 障碍物槽位数")
                self.experiment_slots = (obs_dim - 23) // 5
                if checkpoint.get("observation_schema") != "infocombat_batched_v1":
                    raise ValueError("不支持的实验观测格式")
                if checkpoint.get("action_order") != ["keep", "left", "right", "accel", "decel", "left_accel", "right_accel", "left_decel", "right_decel"]:
                    raise ValueError("实验动作顺序不匹配")
            elif obs_dim != UAVCombatEnv.observation_dim:
                raise ValueError("旧版 ActorCritic 需要 33 维观测")
            self.experiment_source = dict(checkpoint.get("source_config") or {})
            self.net = ExperimentMLP(obs_dim, action_dim, hidden) if self.experiment_format else ActorCritic(obs_dim, action_dim, hidden)
            self.net.load_state_dict(state_dict)
        else:
            raise ValueError("无法识别策略文件：需要 ActorCritic checkpoint、PyTorch 模型或 TorchScript .pt")
        self.net.eval()

    def reset(self, seed: int) -> None:
        # Keep the interface compatible with HeuristicPilot.  Deterministic
        # inference is intentional for reproducible evaluation.
        return None

    def act(self, env: UAVCombatEnv) -> int:
        torch = self._torch
        if self.experiment_format:
            from .experiment_bridge import experiment_observation

            obs = torch.tensor(
                experiment_observation(
                    env,
                    self.role,
                    self.experiment_slots,
                    source_arena_width=float(self.experiment_source.get("arena_width", 15.0)),
                    source_arena_height=float(self.experiment_source.get("arena_height", 15.0)),
                    source_max_speed=float(self.experiment_source.get("max_speed", 1.2)),
                    source_attack_range=float(self.experiment_source.get("attack_range", 2.0)),
                    source_attack_half_angle_deg=float(self.experiment_source.get("attack_half_angle_deg", 22.0)),
                ),
                dtype=torch.float32,
            ).unsqueeze(0)
        else:
            obs = torch.tensor(env.observation33(self.role), dtype=torch.float32).unsqueeze(0)
        return self._action_from_observation(obs, map_to_ui=self.experiment_format)

    def _action_from_observation(self, obs, *, map_to_ui: bool = False) -> int:
        torch = self._torch
        if obs.shape != (1, self.obs_dim) or not torch.isfinite(obs).all():
            raise ValueError(f"策略需要 {self.obs_dim} 维有限观测值")
        with torch.inference_mode():
            out = self.net(obs)
            if isinstance(out, tuple):
                out = out[0]
            if hasattr(out, "logits"):
                out = out.logits
            if not torch.is_tensor(out):
                raise ValueError("策略输出必须是 Tensor")
            if out.ndim == 1:
                out = out.unsqueeze(0)
            if out.shape != (1, 9) or not torch.isfinite(out).all():
                raise ValueError("策略必须输出 9 个有限动作分数")
            action = int(out.argmax(dim=-1).item())
            if map_to_ui:
                from .experiment_bridge import EXPERIMENT_TO_UI

                action = EXPERIMENT_TO_UI[action]
            return action
