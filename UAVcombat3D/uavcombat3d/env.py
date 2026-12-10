from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Iterable

from .config import SphereObstacle, UAVCombat3DConfig
from .geometry import (
    angle_between,
    clamp,
    distance3,
    forward_vector,
    line_segment_intersects_sphere,
    normalize,
    reflect,
    wrap_angle,
    yaw_pitch_from_vector,
)


@dataclass(slots=True)
class UAVState3D:
    x: float
    y: float
    z: float
    speed: float
    yaw: float
    pitch: float

    @property
    def position(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z

    @property
    def forward(self) -> tuple[float, float, float]:
        return forward_vector(self.yaw, self.pitch)

    @property
    def velocity(self) -> tuple[float, float, float]:
        fx, fy, fz = self.forward
        return self.speed * fx, self.speed * fy, self.speed * fz

    def copy(self) -> "UAVState3D":
        return copy.copy(self)


@dataclass(slots=True)
class CombatResult:
    done: bool = False
    winner: str = ""
    reason: str = ""


# (acceleration, yaw, pitch), all normalized to [-1, +1].
# The first nine deliberately preserve the familiar planar action family;
# the remaining actions add climb/dive combinations for 3-D manoeuvre.
DISCRETE_ACTIONS: dict[int, tuple[float, float, float]] = {
    0: (0.0, 0.0, 0.0),       # hold
    1: (0.0, -1.0, 0.0),      # left
    2: (0.0, +1.0, 0.0),      # right
    3: (+1.0, 0.0, 0.0),      # accelerate
    4: (-1.0, 0.0, 0.0),      # decelerate
    5: (+1.0, -1.0, 0.0),
    6: (-1.0, -1.0, 0.0),
    7: (+1.0, +1.0, 0.0),
    8: (-1.0, +1.0, 0.0),
    9: (0.0, 0.0, +1.0),       # climb
    10: (0.0, 0.0, -1.0),      # dive
    11: (+1.0, 0.0, +1.0),
    12: (-1.0, 0.0, +1.0),
    13: (+1.0, 0.0, -1.0),
    14: (-1.0, 0.0, -1.0),
    15: (0.0, -1.0, +1.0),
    16: (0.0, -1.0, -1.0),
    17: (0.0, +1.0, +1.0),
    18: (0.0, +1.0, -1.0),
    19: (+1.0, -1.0, +1.0),
    20: (-1.0, -1.0, +1.0),
    21: (+1.0, -1.0, -1.0),
    22: (-1.0, -1.0, -1.0),
    23: (+1.0, +1.0, +1.0),
    24: (-1.0, +1.0, +1.0),
    25: (+1.0, +1.0, -1.0),
    26: (-1.0, +1.0, -1.0),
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
    9: "爬升",
    10: "俯冲",
    11: "爬升+加速",
    12: "爬升+减速",
    13: "俯冲+加速",
    14: "俯冲+减速",
    15: "左转+爬升",
    16: "左转+俯冲",
    17: "右转+爬升",
    18: "右转+俯冲",
    19: "左转+爬升+加速",
    20: "左转+爬升+减速",
    21: "左转+俯冲+加速",
    22: "左转+俯冲+减速",
    23: "右转+爬升+加速",
    24: "右转+爬升+减速",
    25: "右转+俯冲+加速",
    26: "右转+俯冲+减速",
}


class UAVCombat3DEnv:
    """Decision-level 3-D extension of the referenced 2-D UAVcombat sandbox."""

    def __init__(self, config: UAVCombat3DConfig | None = None):
        self.config = copy.deepcopy(config or UAVCombat3DConfig())
        self.rng = random.Random(self.config.seed)
        self.red = UAVState3D(0, 0, 0, 0, 0, 0)
        self.blue = UAVState3D(0, 0, 0, 0, 0, 0)
        self.obstacles: list[SphereObstacle] = []
        self.red_lock = 0
        self.blue_lock = 0
        self.step_count = 0
        self.result = CombatResult()
        self.last_actions = (0, 0)
        self.red_trail: list[tuple[float, float, float]] = []
        self.blue_trail: list[tuple[float, float, float]] = []
        self.reset(seed=self.config.seed)

    def clone(self) -> "UAVCombat3DEnv":
        return copy.deepcopy(self)

    def reset(self, seed: int | None = None):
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
        self.red_trail = [self.red.position]
        self.blue_trail = [self.blue.position]
        return self.observation(), self.info()

    def new_scene(self):
        return self.reset(seed=self.config.seed + 1)

    def _make_obstacles(self) -> None:
        c = self.config
        self.obstacles = []
        for _ in range(c.obstacle_count):
            placed = False
            for _attempt in range(2000):
                r = self.rng.uniform(c.obstacle_radius_min_m, c.obstacle_radius_max_m)
                # Keep each sphere fully inside the box with an extra visual/spawn margin.
                margin = r + 80.0
                if (
                    c.arena_x_m <= 2 * margin
                    or c.arena_y_m <= 2 * margin
                    or c.arena_z_m <= 2 * margin
                ):
                    continue
                x = self.rng.uniform(margin, c.arena_x_m - margin)
                y = self.rng.uniform(margin, c.arena_y_m - margin)
                z = self.rng.uniform(margin, c.arena_z_m - margin)
                p = (x, y, z)
                if all(
                    distance3(p, (o.x, o.y, o.z)) > r + o.radius + c.obstacle_gap_m
                    for o in self.obstacles
                ):
                    self.obstacles.append(SphereObstacle(x, y, z, r))
                    placed = True
                    break
            if not placed:
                raise ValueError("无法放置指定数量的障碍物，请减小数量、半径或间距。")

    def _sample_uav(self, other: UAVState3D | None) -> UAVState3D:
        c = self.config
        mx = min(c.spawn_margin_m, 0.25 * c.arena_x_m)
        my = min(c.spawn_margin_m, 0.25 * c.arena_y_m)
        mz = min(c.spawn_margin_m, 0.25 * c.arena_z_m)

        for _ in range(5000):
            x = self.rng.uniform(mx, c.arena_x_m - mx)
            y = self.rng.uniform(my, c.arena_y_m - my)
            z = self.rng.uniform(mz, c.arena_z_m - mz)
            p = (x, y, z)
            if any(
                distance3(p, (o.x, o.y, o.z))
                <= o.radius + c.spawn_obstacle_clearance_m
                for o in self.obstacles
            ):
                continue
            if other is not None and distance3(p, other.position) < c.min_initial_separation_m:
                continue
            speed = self.rng.uniform(c.min_speed_mps, c.max_speed_mps)
            yaw = self.rng.uniform(-math.pi, math.pi)
            pitch = self.rng.uniform(math.radians(-min(12.0, c.max_abs_pitch_deg)), math.radians(min(12.0, c.max_abs_pitch_deg)))
            return UAVState3D(x, y, z, speed, yaw, pitch)

        raise ValueError("出生约束无法满足，请减小初始距离或障碍物净空。")

    @staticmethod
    def decode_action(action: int | Iterable[float]) -> tuple[float, float, float]:
        if isinstance(action, int):
            if action not in DISCRETE_ACTIONS:
                raise ValueError(f"action must be 0..26, got {action}")
            return DISCRETE_ACTIONS[action]
        values = list(action)
        if len(values) != 3:
            raise ValueError("continuous action must contain [accel_norm, yaw_norm, pitch_norm]")
        return tuple(clamp(float(v), -1.0, 1.0) for v in values)  # type: ignore[return-value]

    def _advance(self, previous: UAVState3D, action: int | Iterable[float]) -> UAVState3D:
        accel_norm, yaw_norm, pitch_norm = self.decode_action(action)
        c = self.config

        speed = clamp(
            previous.speed + accel_norm * c.max_accel_mps2 * c.dt_s,
            c.min_speed_mps,
            c.max_speed_mps,
        )
        yaw = wrap_angle(previous.yaw + yaw_norm * c.max_yaw_rate_rad_s * c.dt_s)
        pitch_lim = math.radians(c.max_abs_pitch_deg)
        pitch = clamp(
            previous.pitch + pitch_norm * c.max_pitch_rate_rad_s * c.dt_s,
            -pitch_lim,
            +pitch_lim,
        )

        fx, fy, fz = forward_vector(yaw, pitch)
        current = UAVState3D(
            previous.x + speed * fx * c.dt_s,
            previous.y + speed * fy * c.dt_s,
            previous.z + speed * fz * c.dt_s,
            speed,
            yaw,
            pitch,
        )
        if c.obstacle_bounce:
            current = self._bounce(previous, current)
        return current

    def _bounce(self, previous: UAVState3D, current: UAVState3D) -> UAVState3D:
        for obs in self.obstacles:
            center = (obs.x, obs.y, obs.z)
            if distance3(current.position, center) > obs.radius:
                continue

            normal = (
                current.x - obs.x,
                current.y - obs.y,
                current.z - obs.z,
            )
            if distance3(current.position, center) < 1e-9:
                normal = (
                    previous.x - obs.x,
                    previous.y - obs.y,
                    previous.z - obs.z,
                )
            normal = normalize(normal, (1.0, 0.0, 0.0))

            reflected = reflect(current.velocity, normal)
            yaw, pitch = yaw_pitch_from_vector(reflected)
            pitch_lim = math.radians(self.config.max_abs_pitch_deg)
            pitch = clamp(pitch, -pitch_lim, pitch_lim)

            pad = 1.0
            current.x = obs.x + normal[0] * (obs.radius + pad)
            current.y = obs.y + normal[1] * (obs.radius + pad)
            current.z = obs.z + normal[2] * (obs.radius + pad)
            current.yaw = yaw
            current.pitch = pitch
        return current

    def _inside(self, s: UAVState3D) -> bool:
        c = self.config
        return (
            0.0 <= s.x <= c.arena_x_m
            and 0.0 <= s.y <= c.arena_y_m
            and 0.0 <= s.z <= c.arena_z_m
        )

    def boundary_distance(self, s: UAVState3D) -> float:
        c = self.config
        return min(
            s.x,
            c.arena_x_m - s.x,
            s.y,
            c.arena_y_m - s.y,
            s.z,
            c.arena_z_m - s.z,
        )

    def line_of_sight_blocked(
        self,
        a: UAVState3D | None = None,
        b: UAVState3D | None = None,
    ) -> bool:
        a = a or self.red
        b = b or self.blue
        for o in self.obstacles:
            if line_segment_intersects_sphere(
                a.position,
                b.position,
                (o.x, o.y, o.z),
                o.radius,
            ):
                return True
        return False

    def attack_geometry(
        self,
        attacker: UAVState3D,
        target: UAVState3D,
    ) -> tuple[float, float, bool]:
        c = self.config
        rel = (
            target.x - attacker.x,
            target.y - attacker.y,
            target.z - attacker.z,
        )
        d = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
        angle = angle_between(attacker.forward, rel)
        valid = d <= c.attack_range_m and angle <= math.radians(c.attack_half_angle_deg)
        if valid and c.obstacle_blocks_lock and self.line_of_sight_blocked(attacker, target):
            valid = False
        return d, angle, valid

    def step(
        self,
        red_action: int | Iterable[float],
        blue_action: int | Iterable[float],
    ):
        if self.result.done:
            return self.observation(), 0.0, True, False, self.info()

        old_red, old_blue = self.red.copy(), self.blue.copy()
        self.red = self._advance(old_red, red_action)
        self.blue = self._advance(old_blue, blue_action)
        self.step_count += 1
        self.last_actions = (
            int(red_action) if isinstance(red_action, int) else -1,
            int(blue_action) if isinstance(blue_action, int) else -1,
        )
        self._append_trails()

        _, _, red_attack = self.attack_geometry(self.red, self.blue)
        _, _, blue_attack = self.attack_geometry(self.blue, self.red)
        self.red_lock = self.red_lock + 1 if red_attack else 0
        self.blue_lock = self.blue_lock + 1 if blue_attack else 0

        red_out, blue_out = not self._inside(self.red), not self._inside(self.blue)
        red_hit = self.red_lock >= self.config.lock_steps_required
        blue_hit = self.blue_lock >= self.config.lock_steps_required
        collision = (
            distance3(self.red.position, self.blue.position)
            <= self.config.collision_distance_m
        )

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
        return self.observation(), reward, self.result.done, False, self.info()

    def _append_trails(self) -> None:
        self.red_trail.append(self.red.position)
        self.blue_trail.append(self.blue.position)
        n = max(2, self.config.trail_length)
        self.red_trail = self.red_trail[-n:]
        self.blue_trail = self.blue_trail[-n:]

    def observation(self, role: str = "red") -> list[float]:
        """A compact normalized observation for RL experiments.

        This is intentionally documented rather than pretending to be compatible
        with the 2-D 33-D thesis serialization. It contains 6-DoF-like decision
        states (without roll dynamics), relative geometry, lock/LOS information,
        boundary clearance, and summaries for up to five spheres.
        """
        if role not in {"red", "blue"}:
            raise ValueError("role must be 'red' or 'blue'")
        c = self.config
        own, opp = (self.red, self.blue) if role == "red" else (self.blue, self.red)
        own_lock, opp_lock = (self.red_lock, self.blue_lock) if role == "red" else (self.blue_lock, self.red_lock)

        scale = math.sqrt(c.arena_x_m ** 2 + c.arena_y_m ** 2 + c.arena_z_m ** 2)
        rel = (
            opp.x - own.x,
            opp.y - own.y,
            opp.z - own.z,
        )
        d = max(1e-9, math.sqrt(sum(v * v for v in rel)))
        rel_u = tuple(v / d for v in rel)
        own_v = own.velocity
        opp_v = opp.velocity
        closing = sum((own_v[i] - opp_v[i]) * rel_u[i] for i in range(3))

        f = [
            2 * own.x / c.arena_x_m - 1,
            2 * own.y / c.arena_y_m - 1,
            2 * own.z / c.arena_z_m - 1,
            2 * opp.x / c.arena_x_m - 1,
            2 * opp.y / c.arena_y_m - 1,
            2 * opp.z / c.arena_z_m - 1,
            2 * (own.speed - c.min_speed_mps) / (c.max_speed_mps - c.min_speed_mps) - 1,
            2 * (opp.speed - c.min_speed_mps) / (c.max_speed_mps - c.min_speed_mps) - 1,
            own.yaw / math.pi,
            own.pitch / math.radians(c.max_abs_pitch_deg),
            opp.yaw / math.pi,
            opp.pitch / math.radians(c.max_abs_pitch_deg),
            min(1.0, d / scale),
            rel_u[0],
            rel_u[1],
            rel_u[2],
            clamp(closing / (2 * c.max_speed_mps), -1.0, 1.0),
            1.0 if self.line_of_sight_blocked(own, opp) else 0.0,
            own_lock / max(1, c.lock_steps_required),
            opp_lock / max(1, c.lock_steps_required),
            clamp(self.boundary_distance(own) / (0.5 * min(c.arena_x_m, c.arena_y_m, c.arena_z_m)), -1.0, 1.0),
            clamp(self.boundary_distance(opp) / (0.5 * min(c.arena_x_m, c.arena_y_m, c.arena_z_m)), -1.0, 1.0),
        ]
        # Two clearances per sphere for the first five spheres.
        for i in range(5):
            if i < len(self.obstacles):
                o = self.obstacles[i]
                f.append(clamp((distance3(own.position, (o.x, o.y, o.z)) - o.radius) / scale, -1.0, 1.0))
                f.append(clamp((distance3(opp.position, (o.x, o.y, o.z)) - o.radius) / scale, -1.0, 1.0))
            else:
                f.extend([1.0, 1.0])
        f.extend([
            own_v[0] / c.max_speed_mps,
            own_v[1] / c.max_speed_mps,
            own_v[2] / c.max_speed_mps,
            opp_v[0] / c.max_speed_mps,
            opp_v[1] / c.max_speed_mps,
            opp_v[2] / c.max_speed_mps,
        ])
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
            "red_action_name": ACTION_NAMES.get(self.last_actions[0], "连续动作"),
            "blue_action_name": ACTION_NAMES.get(self.last_actions[1], "连续动作"),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "red": asdict(self.red),
            "blue": asdict(self.blue),
            "obstacles": [asdict(o) for o in self.obstacles],
            "red_trail": [list(p) for p in self.red_trail],
            "blue_trail": [list(p) for p in self.blue_trail],
            "info": self.info(),
            "action_count": len(DISCRETE_ACTIONS),
        }
