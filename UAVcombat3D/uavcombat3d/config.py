from __future__ import annotations

from dataclasses import asdict, dataclass
from math import pi
from typing import Any


@dataclass(slots=True)
class SphereObstacle:
    """A spherical obstacle in world coordinates, metres."""

    x: float
    y: float
    z: float
    radius: float


@dataclass(slots=True)
class UAVCombat3DConfig:
    """Common environment parameters.

    Parameters inherited from the referenced 2-D UAVcombat implementation keep
    the same defaults where a direct 3-D analogue exists. 3-D-only parameters
    (arena_z_m, pitch limits/rate) are explicit so they can be changed without
    touching the environment code.
    """

    # Arena
    arena_x_m: float = 3000.0
    arena_y_m: float = 3000.0
    arena_z_m: float = 3000.0

    # Discrete decision / kinematics
    dt_s: float = 0.25
    min_speed_mps: float = 30.0
    max_speed_mps: float = 240.0
    max_accel_mps2: float = 100.0
    max_yaw_rate_rad_s: float = pi / 2.0
    max_pitch_rate_rad_s: float = pi / 2.0
    max_abs_pitch_deg: float = 60.0

    # Engagement
    attack_range_m: float = 450.0
    attack_half_angle_deg: float = 28.0
    lock_steps_required: int = 3
    max_steps: int = 260
    min_initial_separation_m: float = 480.0

    # Obstacles: defaults follow the public 2-D code, but become spheres.
    obstacle_bounce: bool = True
    obstacle_count: int = 5
    obstacle_radius_min_m: float = 140.0
    obstacle_radius_max_m: float = 240.0
    obstacle_gap_m: float = 100.0
    obstacle_blocks_lock: bool = False

    # Spawn / collision
    spawn_margin_m: float = 160.0
    spawn_obstacle_clearance_m: float = 80.0
    collision_terminal: bool = False
    collision_distance_m: float = 30.0

    # Reproducibility / UI
    seed: int = 0
    seed_name: str = "默认三维场景"
    trail_length: int = 180

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_from_mapping(self, values: dict[str, Any]) -> None:
        import json
        import math
        from pathlib import Path
        schema = json.loads((Path(__file__).parent / "static" / "params.json").read_text(encoding="utf-8"))
        candidate = self.to_dict()
        for key, value in values.items():
            if key not in schema:
                raise ValueError(f"Unknown parameter: {key}")
            candidate[key] = value
        for key, spec in schema.items():
            value = candidate[key]
            kind = spec["type"]
            if kind == "boolean":
                valid = isinstance(value, bool)
            elif kind == "string":
                valid = isinstance(value, str) and len(value) <= 100
            else:
                valid = (not isinstance(value, bool) and isinstance(value, (int, float))
                         and math.isfinite(value) and spec["min"] <= value <= spec["max"]
                         and (kind != "integer" or int(value) == value))
                if valid and kind == "integer":
                    candidate[key] = int(value)
            if not valid:
                raise ValueError(f"{spec['label']}：输入值无效")
        if candidate["obstacle_radius_min_m"] > candidate["obstacle_radius_max_m"]:
            raise ValueError("最小半径不能大于最大半径")
        if candidate["min_speed_mps"] >= candidate["max_speed_mps"]:
            raise ValueError("最小速度必须小于最大速度")
        if candidate["obstacle_count"] and 2 * (candidate["obstacle_radius_max_m"] + 80) >= min(candidate[k] for k in ("arena_x_m", "arena_y_m", "arena_z_m")):
            raise ValueError("最大球体半径过大：需要小于最短边的一半减去80 m")
        for key, value in candidate.items():
            setattr(self, key, value)
