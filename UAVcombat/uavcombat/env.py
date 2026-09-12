from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from .config import THESIS_OBSTACLES, ObstacleConfig, UAVCombatConfig
from .geometry import bearing, clamp, distance, line_intersects_circle, point_segment_distance, signed_bearing_error, wrap_angle


@dataclass(slots=True)
class UAVState:
    x: float
    y: float
    speed: float
    heading: float

    def copy(self) -> "UAVState":
        return UAVState(self.x, self.y, self.speed, self.heading)

    @property
    def vx(self) -> float:
        return self.speed * math.cos(self.heading)

    @property
    def vy(self) -> float:
        return self.speed * math.sin(self.heading)


@dataclass(slots=True)
class CombatResult:
    done: bool = False
    winner: str | None = None  # "red", "blue", "draw"
    reason: str = "running"


# 9 discrete maneuver commands required by the Chapter 4 experiments.
# Values are (normalized longitudinal acceleration, normalized turn rate).
DISCRETE_ACTIONS: dict[int, tuple[float, float]] = {
    0: (0.0, 0.0),   # hold
    1: (0.0, +1.0),  # left
    2: (0.0, -1.0),  # right
    3: (+1.0, 0.0),  # accelerate
    4: (-1.0, 0.0),  # decelerate
    5: (+1.0, +1.0), # accelerate + left
    6: (-1.0, +1.0), # decelerate + left
    7: (+1.0, -1.0), # accelerate + right
    8: (-1.0, -1.0), # decelerate + right
}

ACTION_NAMES = {
    0: "保持",
    1: "左转",
    2: "右转",
    3: "加速",
    4: "减速",
    5: "左转+加速",
    6: "左转+减速",
    7: "右转+加速",
    8: "右转+减速",
}


class UAVCombatEnv:
    """Thesis-oriented 2-D one-vs-one UAV close-combat simulator.

    The default numerical parameters follow the shared environment in Chapter 2.
    The API is intentionally dependency-light so the same environment can be used
    in the portable visualizer and in PyTorch training code.
    """

    observation_dim = 33
    action_dim = 9

    def __init__(self, config: UAVCombatConfig | None = None):
        self.config = copy.deepcopy(config or UAVCombatConfig.thesis_default())
        self.rng = random.Random(self.config.seed)
        self.red = UAVState(0, 0, 0, 0)
        self.blue = UAVState(0, 0, 0, 0)
        self.obstacles: list[ObstacleConfig] = []
        self.red_lock = 0
        self.blue_lock = 0
        self.step_count = 0
        self.result = CombatResult()
        self.last_actions = (0, 0)
        self.red_trail: list[tuple[float, float]] = []
        self.blue_trail: list[tuple[float, float]] = []
        self.reset(seed=self.config.seed)

    def clone(self) -> "UAVCombatEnv":
        return copy.deepcopy(self)

    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        if seed is not None:
            self.config.seed = int(seed)
        self.rng = random.Random(self.config.seed)
        self._make_obstacles()
        self.red = self._sample_uav(None)
        self.blue = self._sample_uav(self.red)
        self.red_lock = 0
        self.blue_lock = 0
        self.step_count = 0
        self.result = CombatResult()
        self.last_actions = (0, 0)
        self.red_trail = [(self.red.x, self.red.y)]
        self.blue_trail = [(self.blue.x, self.blue.y)]
        return self.observation33(), self.info()

    def _make_obstacles(self) -> None:
        if self.config.fixed_obstacles and self.config.obstacle_count == 5:
            self.obstacles = [ObstacleConfig(o.x, o.y, o.radius) for o in THESIS_OBSTACLES]
            return
        self.obstacles = []
        for _ in range(self.config.obstacle_count):
            r = self.rng.uniform(self.config.obstacle_radius_min_m, self.config.obstacle_radius_max_m)
            margin = r + 80.0
            for _attempt in range(300):
                x = self.rng.uniform(margin, self.config.arena_width_m - margin)
                y = self.rng.uniform(margin, self.config.arena_height_m - margin)
                if all(distance(x, y, o.x, o.y) > r + o.radius + 100.0 for o in self.obstacles):
                    self.obstacles.append(ObstacleConfig(x, y, r))
                    break

    def _sample_uav(self, other: UAVState | None) -> UAVState:
        c = self.config
        for _ in range(3000):
            x = self.rng.uniform(c.spawn_margin_m, c.arena_width_m - c.spawn_margin_m)
            y = self.rng.uniform(c.spawn_margin_m, c.arena_height_m - c.spawn_margin_m)
            if any(distance(x, y, o.x, o.y) <= o.radius + c.spawn_obstacle_clearance_m for o in self.obstacles):
                continue
            if other is not None and distance(x, y, other.x, other.y) < c.min_initial_separation_m:
                continue
            speed = self.rng.uniform(max(c.min_speed_mps, 90.0), min(c.max_speed_mps, 180.0))
            heading = self.rng.uniform(-math.pi, math.pi)
            return UAVState(x, y, speed, heading)
        # Fallback is deterministic and still respects the public arena.
        return UAVState(500.0 if other is None else 2500.0, 1500.0, 140.0, 0.0 if other is None else math.pi)

    @staticmethod
    def decode_action(action: int | Iterable[float]) -> tuple[float, float]:
        if isinstance(action, int):
            if action not in DISCRETE_ACTIONS:
                raise ValueError(f"action must be 0..8, got {action}")
            return DISCRETE_ACTIONS[action]
        values = list(action)
        if len(values) != 2:
            raise ValueError("continuous action must contain [accel_norm, turn_norm]")
        return clamp(float(values[0]), -1.0, 1.0), clamp(float(values[1]), -1.0, 1.0)

    def _advance(self, state: UAVState, action: int | Iterable[float]) -> UAVState:
        accel_norm, turn_norm = self.decode_action(action)
        c = self.config
        speed = clamp(state.speed + accel_norm * c.max_accel_mps2 * c.dt_s, c.min_speed_mps, c.max_speed_mps)
        heading = wrap_angle(state.heading + turn_norm * c.max_turn_rate_rad_s * c.dt_s)
        # Semi-implicit Euler: command first, then translate with the commanded state.
        x = state.x + speed * math.cos(heading) * c.dt_s
        y = state.y + speed * math.sin(heading) * c.dt_s
        next_state = UAVState(x, y, speed, heading)
        if c.obstacle_bounce:
            next_state = self._bounce(state, next_state)
        return next_state

    def _bounce(self, previous: UAVState, current: UAVState) -> UAVState:
        for obs in self.obstacles:
            d = distance(current.x, current.y, obs.x, obs.y)
            if d > obs.radius:
                continue
            nx = current.x - obs.x
            ny = current.y - obs.y
            n = math.hypot(nx, ny)
            if n < 1e-9:
                nx, ny, n = previous.x - obs.x, previous.y - obs.y, distance(previous.x, previous.y, obs.x, obs.y)
            if n < 1e-9:
                nx, ny, n = 1.0, 0.0, 1.0
            nx, ny = nx / n, ny / n
            vx, vy = current.vx, current.vy
            dot = vx * nx + vy * ny
            rvx, rvy = vx - 2.0 * dot * nx, vy - 2.0 * dot * ny
            pad = 1.0
            current.x = obs.x + nx * (obs.radius + pad)
            current.y = obs.y + ny * (obs.radius + pad)
            current.heading = math.atan2(rvy, rvx)
        return current

    def _inside(self, s: UAVState) -> bool:
        return 0.0 <= s.x <= self.config.arena_width_m and 0.0 <= s.y <= self.config.arena_height_m

    def attack_geometry(self, attacker: UAVState, target: UAVState) -> tuple[float, float, bool]:
        d = distance(attacker.x, attacker.y, target.x, target.y)
        angle = abs(signed_bearing_error(attacker.x, attacker.y, attacker.heading, target.x, target.y))
        valid = d <= self.config.attack_range_m and angle <= math.radians(self.config.attack_half_angle_deg)
        return d, angle, valid

    def line_of_sight_blocked(self) -> bool:
        for o in self.obstacles:
            if line_intersects_circle(self.red.x, self.red.y, self.blue.x, self.blue.y, o.x, o.y, o.radius):
                return True
        return False

    def boundary_distance(self, s: UAVState) -> float:
        return min(s.x, self.config.arena_width_m - s.x, s.y, self.config.arena_height_m - s.y)

    def step(self, red_action: int | Iterable[float], blue_action: int | Iterable[float]):
        if self.result.done:
            return self.observation33(), 0.0, True, False, self.info()

        old_red, old_blue = self.red.copy(), self.blue.copy()
        self.red = self._advance(old_red, red_action)
        self.blue = self._advance(old_blue, blue_action)
        self.step_count += 1
        self.last_actions = (int(red_action) if isinstance(red_action, int) else -1,
                             int(blue_action) if isinstance(blue_action, int) else -1)
        self._append_trails()

        _, _, red_attack = self.attack_geometry(self.red, self.blue)
        _, _, blue_attack = self.attack_geometry(self.blue, self.red)
        self.red_lock = self.red_lock + 1 if red_attack else 0
        self.blue_lock = self.blue_lock + 1 if blue_attack else 0

        red_out, blue_out = not self._inside(self.red), not self._inside(self.blue)
        red_hit = self.red_lock >= self.config.lock_steps_required
        blue_hit = self.blue_lock >= self.config.lock_steps_required
        collision = distance(self.red.x, self.red.y, self.blue.x, self.blue.y) <= self.config.collision_distance_m

        if red_out and blue_out:
            self.result = CombatResult(True, "draw", "both_out_of_bounds")
        elif red_out:
            self.result = CombatResult(True, "blue", "red_out_of_bounds")
        elif blue_out:
            self.result = CombatResult(True, "red", "blue_out_of_bounds")
        elif red_hit and blue_hit:
            self.result = CombatResult(True, "draw", "simultaneous_lock")
        elif red_hit:
            self.result = CombatResult(True, "red", "red_lock")
        elif blue_hit:
            self.result = CombatResult(True, "blue", "blue_lock")
        elif self.config.collision_terminal and collision:
            self.result = CombatResult(True, "draw", "collision")
        elif self.step_count >= self.config.max_steps:
            self.result = CombatResult(True, "draw", "timeout")

        reward = 0.0
        if self.result.done:
            reward = 1.0 if self.result.winner == "red" else -1.0 if self.result.winner == "blue" else 0.0
        info = self.info()
        info["dense_reward_red"] = self._dense_reward(red_action)
        return self.observation33(), reward, self.result.done, False, info

    def _append_trails(self) -> None:
        self.red_trail.append((self.red.x, self.red.y))
        self.blue_trail.append((self.blue.x, self.blue.y))
        n = max(2, self.config.trail_length)
        self.red_trail = self.red_trail[-n:]
        self.blue_trail = self.blue_trail[-n:]

    def _dense_reward(self, red_action: int | Iterable[float]) -> float:
        d, a_r, _ = self.attack_geometry(self.red, self.blue)
        _, a_b, _ = self.attack_geometry(self.blue, self.red)
        angle_adv = (a_b - a_r) / math.pi
        distance_term = 1.0 - min(1.0, abs(d - 0.7 * self.config.attack_range_m) / self.config.attack_range_m)
        lock_term = self.red_lock / max(1, self.config.lock_steps_required) - self.blue_lock / max(1, self.config.lock_steps_required)
        boundary = clamp(self.boundary_distance(self.red) / 500.0, 0.0, 1.0)
        effort = abs(self.decode_action(red_action)[0]) + 0.4 * abs(self.decode_action(red_action)[1])
        return 0.45 * angle_adv + 0.25 * distance_term + 0.2 * lock_term + 0.1 * boundary - 0.02 * effort

    def observation33(self, role: str = "red") -> list[float]:
        """Return the 33-D Chapter-4 style joint feature vector.

        The thesis specifies the semantic groups and total dimension, but not the
        exact per-index serialization. This implementation uses a documented,
        deterministic layout while preserving all specified feature groups.
        """
        c = self.config
        if role not in {"red", "blue"}:
            raise ValueError("role must be red or blue")
        r, b = (self.red, self.blue) if role == "red" else (self.blue, self.red)
        own_lock, opponent_lock = (self.red_lock, self.blue_lock) if role == "red" else (self.blue_lock, self.red_lock)
        d = distance(r.x, r.y, b.x, b.y)
        ar = signed_bearing_error(r.x, r.y, r.heading, b.x, b.y)
        ab = signed_bearing_error(b.x, b.y, b.heading, r.x, r.y)
        heading_diff = wrap_angle(b.heading - r.heading)
        ux = (b.x - r.x) / max(d, 1e-6)
        uy = (b.y - r.y) / max(d, 1e-6)
        closing = (r.vx - b.vx) * ux + (r.vy - b.vy) * uy
        los = 1.0 if self.line_of_sight_blocked() else 0.0

        f: list[float] = [
            2.0 * r.x / c.arena_width_m - 1.0,
            2.0 * r.y / c.arena_height_m - 1.0,
            2.0 * b.x / c.arena_width_m - 1.0,
            2.0 * b.y / c.arena_height_m - 1.0,
            2.0 * (r.speed - c.min_speed_mps) / (c.max_speed_mps - c.min_speed_mps) - 1.0,
            2.0 * (b.speed - c.min_speed_mps) / (c.max_speed_mps - c.min_speed_mps) - 1.0,
            r.heading / math.pi,
            b.heading / math.pi,
            min(1.0, d / math.hypot(c.arena_width_m, c.arena_height_m)),
            ar / math.pi,
            ab / math.pi,
            heading_diff / math.pi,
            clamp(closing / (2.0 * c.max_speed_mps), -1.0, 1.0),
            los,
            own_lock / max(1, c.lock_steps_required),
            opponent_lock / max(1, c.lock_steps_required),
            clamp(self.boundary_distance(r) / (0.5 * min(c.arena_width_m, c.arena_height_m)), -1.0, 1.0),
            clamp(self.boundary_distance(b) / (0.5 * min(c.arena_width_m, c.arena_height_m)), -1.0, 1.0),
        ]
        # 11 obstacle geometry summary features: red/blue clearances to the first
        # five obstacles plus the minimum obstacle clearance to the line of sight.
        for i in range(5):
            if i < len(self.obstacles):
                o = self.obstacles[i]
                scale = math.hypot(c.arena_width_m, c.arena_height_m)
                f.append(clamp((distance(r.x, r.y, o.x, o.y) - o.radius) / scale, -1.0, 1.0))
                f.append(clamp((distance(b.x, b.y, o.x, o.y) - o.radius) / scale, -1.0, 1.0))
            else:
                f.extend([1.0, 1.0])
        if self.obstacles:
            min_los_clearance = min(point_segment_distance(o.x, o.y, r.x, r.y, b.x, b.y) - o.radius for o in self.obstacles)
            f.append(clamp(min_los_clearance / 500.0, -1.0, 1.0))
        else:
            f.append(1.0)
        # Explicit velocity components of both UAVs.
        f.extend([r.vx / c.max_speed_mps, r.vy / c.max_speed_mps, b.vx / c.max_speed_mps, b.vy / c.max_speed_mps])
        if len(f) != 33:
            raise AssertionError(f"expected 33 features, got {len(f)}")
        return f

    def info(self) -> dict[str, Any]:
        d, red_angle, red_attack = self.attack_geometry(self.red, self.blue)
        _, blue_angle, blue_attack = self.attack_geometry(self.blue, self.red)
        return {
            "step": self.step_count,
            "sim_time_s": self.step_count * self.config.dt_s,
            "distance_m": d,
            "red_attack_angle_deg": math.degrees(red_angle),
            "blue_attack_angle_deg": math.degrees(blue_angle),
            "red_attack_geometry": red_attack,
            "blue_attack_geometry": blue_attack,
            "red_lock": self.red_lock,
            "blue_lock": self.blue_lock,
            "los_blocked": self.line_of_sight_blocked(),
            "winner": self.result.winner,
            "reason": self.result.reason,
            "done": self.result.done,
            "red_action": self.last_actions[0],
            "blue_action": self.last_actions[1],
        }

    def snapshot(self) -> dict[str, Any]:
        info = self.info()
        return {
            "config": {
                "arena_width_m": self.config.arena_width_m,
                "arena_height_m": self.config.arena_height_m,
                "attack_range_m": self.config.attack_range_m,
                "attack_half_angle_deg": self.config.attack_half_angle_deg,
                "lock_steps_required": self.config.lock_steps_required,
                "max_steps": self.config.max_steps,
                "seed": self.config.seed,
                "seed_name": self.config.seed_name,
                "fixed_obstacles": self.config.fixed_obstacles,
                "obstacle_count": self.config.obstacle_count,
                "obstacle_radius_min_m": self.config.obstacle_radius_min_m,
                "obstacle_radius_max_m": self.config.obstacle_radius_max_m,
            },
            "red": asdict(self.red),
            "blue": asdict(self.blue),
            "obstacles": [asdict(o) for o in self.obstacles],
            "red_trail": self.red_trail,
            "blue_trail": self.blue_trail,
            "info": info,
        }
