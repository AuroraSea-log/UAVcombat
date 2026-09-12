from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import pi
from typing import Any


@dataclass(slots=True)
class ObstacleConfig:
    x: float
    y: float
    radius: float


THESIS_OBSTACLES = [
    ObstacleConfig(1500.0, 1480.0, 230.0),
    ObstacleConfig(800.0, 840.0, 170.0),
    ObstacleConfig(2240.0, 800.0, 180.0),
    ObstacleConfig(880.0, 2160.0, 160.0),
    ObstacleConfig(2180.0, 2120.0, 170.0),
]


@dataclass(slots=True)
class UAVCombatConfig:
    # Thesis-backed public environment parameters (Chapter 2).
    arena_width_m: float = 3000.0
    arena_height_m: float = 3000.0
    dt_s: float = 0.25
    min_speed_mps: float = 30.0
    max_speed_mps: float = 240.0
    max_accel_mps2: float = 100.0
    max_turn_rate_rad_s: float = pi / 2.0
    attack_range_m: float = 450.0
    attack_half_angle_deg: float = 28.0
    lock_steps_required: int = 3
    max_steps: int = 260
    min_initial_separation_m: float = 480.0
    alternating_training_rounds: int = 15

    # Environment behavior.
    obstacle_bounce: bool = True
    fixed_obstacles: bool = True
    obstacle_count: int = 5
    obstacle_radius_min_m: float = 140.0
    obstacle_radius_max_m: float = 240.0
    obstacles: list[ObstacleConfig] = field(
        default_factory=lambda: [ObstacleConfig(o.x, o.y, o.radius) for o in THESIS_OBSTACLES]
    )
    seed: int = 0

    # Implementation details that the thesis does not numerically specify.
    spawn_margin_m: float = 120.0
    spawn_obstacle_clearance_m: float = 80.0
    collision_terminal: bool = False
    collision_distance_m: float = 30.0
    timeout_is_draw: bool = True

    # Rendering / demo policy options.
    trail_length: int = 96

    # User-facing label for a reproducible scenario.  The numeric seed remains
    # the source of randomness; this label is only used in reports and exports.
    seed_name: str = "默认场景"

    @classmethod
    def thesis_default(cls, seed: int = 0) -> "UAVCombatConfig":
        return cls(seed=seed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_from_mapping(self, values: dict[str, Any]) -> None:
        editable = {
            "seed": int,
            "seed_name": str,
            "fixed_obstacles": bool,
            "obstacle_count": int,
            "obstacle_radius_min_m": float,
            "obstacle_radius_max_m": float,
            "attack_range_m": float,
            "attack_half_angle_deg": float,
            "max_steps": int,
            "collision_terminal": bool,
        }
        for key, cast in editable.items():
            if key not in values:
                continue
            value = values[key]
            if cast is bool:
                if isinstance(value, str):
                    value = value.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    value = bool(value)
            else:
                value = cast(value)
            setattr(self, key, value)
        self.obstacle_count = max(0, min(24, self.obstacle_count))
        self.obstacle_radius_min_m = max(10.0, min(800.0, self.obstacle_radius_min_m))
        self.obstacle_radius_max_m = max(self.obstacle_radius_min_m, min(900.0, self.obstacle_radius_max_m))
        self.attack_range_m = max(50.0, min(1500.0, self.attack_range_m))
        self.attack_half_angle_deg = max(2.0, min(90.0, self.attack_half_angle_deg))
        self.max_steps = max(10, min(5000, self.max_steps))
