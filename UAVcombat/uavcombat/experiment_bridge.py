"""Feature/action contract for the experiment's BatchedUAVCombatEnv.observe.

Coordinates and speeds are normalized from the visualizer's metre units. This
adapts observations; it does not replace the visualizer's dynamics or reset law.
The source schema is 19 situation values + 5 per obstacle slot + 4 velocities.
"""
from __future__ import annotations

import math

from .env import UAVCombatEnv
from .geometry import clamp, distance, signed_bearing_error, wrap_angle


EXPERIMENT_SCHEMA = "infocombat_batched_v1"
# Experiment: 6 = right+accel, 7 = left+decel; visualizer reverses those IDs.
EXPERIMENT_TO_UI = (0, 1, 2, 3, 4, 5, 7, 6, 8)


def experiment_observation(
    env: UAVCombatEnv,
    role: str,
    slots: int,
    *,
    source_arena_width: float = 15.0,
    source_arena_height: float = 15.0,
    source_max_speed: float = 1.2,
    source_attack_range: float = 2.0,
    source_attack_half_angle_deg: float = 22.0,
) -> list[float]:
    if role not in {"red", "blue"}:
        raise ValueError("role must be red or blue")
    c = env.config
    if not all(math.isfinite(v) and v > 0 for v in (
        source_arena_width, source_arena_height, source_max_speed, source_attack_range,
    )) or not 0 < source_attack_half_angle_deg <= 180:
        raise ValueError("实验策略的空域、速度与攻击参数无效")
    scale_x = c.arena_width_m / source_arena_width
    scale_y = c.arena_height_m / source_arena_height
    if slots < 0 or slots > 24:
        raise ValueError("obstacle slots must be 0..24")
    if not math.isclose(scale_x, scale_y, rel_tol=1e-6):
        raise ValueError("实验策略要求空域按相同比例缩放，不能拉伸长宽比")
    own, opponent = (env.red, env.blue) if role == "red" else (env.blue, env.red)
    diag = math.hypot(source_arena_width, source_arena_height)
    d = max(distance(own.x, own.y, opponent.x, opponent.y), 1e-9 * scale_x)
    own_angle = abs(signed_bearing_error(own.x, own.y, own.heading, opponent.x, opponent.y))
    opp_angle = abs(signed_bearing_error(opponent.x, opponent.y, opponent.heading, own.x, own.y))
    los = env.line_of_sight_blocked()
    half = math.radians(source_attack_half_angle_deg)
    vmax = source_max_speed * scale_x
    attack_range = source_attack_range * scale_x
    # Positive means approaching, for either role. Speeds use the same spatial
    # scale as positions and the experiment's normalization constants.
    closing = ((own.vx - opponent.vx) * (opponent.x - own.x)
               + (own.vy - opponent.vy) * (opponent.y - own.y)) / max(d, 1e-9)
    values = [
        2 * own.x / c.arena_width_m - 1,
        2 * own.y / c.arena_height_m - 1,
        2 * own.speed / vmax - 1,
        math.cos(own.heading), math.sin(own.heading),
        2 * opponent.x / c.arena_width_m - 1,
        2 * opponent.y / c.arena_height_m - 1,
        2 * opponent.speed / vmax - 1,
        math.cos(opponent.heading), math.sin(opponent.heading),
        2 * (d / scale_x) / diag - 1, own_angle / math.pi, opp_angle / math.pi,
        abs(wrap_angle(own.heading - opponent.heading)) / math.pi,
        closing / (2 * vmax), float(los),
        float(d <= attack_range and own_angle <= half and not los),
        float(d <= attack_range and opp_angle <= half and not los),
        clamp(env.boundary_distance(own) / (min(c.arena_width_m, c.arena_height_m) * .25), 0, 1),
    ]
    for index in range(slots):
        if index >= len(env.obstacles):
            values.extend([0., 0., 0., 0., 0.])
            continue
        o = env.obstacles[index]
        values.extend([
            1., 2 * o.x / c.arena_width_m - 1, 2 * o.y / c.arena_height_m - 1,
            (o.radius / scale_x) / max(source_arena_width, source_arena_height),
            2 * (distance(own.x, own.y, o.x, o.y) / scale_x) / diag - 1,
        ])
    values.extend([own.vx / vmax, own.vy / vmax,
                   opponent.vx / vmax, opponent.vy / vmax])
    return [clamp(v, -1., 1.) for v in values]
