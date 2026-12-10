from __future__ import annotations

import math

from .env import DISCRETE_ACTIONS, UAVCombat3DEnv, UAVState3D
from .geometry import angle_diff, distance3, yaw_pitch_from_vector


def quantize_action(accel: float, yaw: float, pitch: float) -> int:
    """Nearest of the 27 discrete 3-D actions."""
    best = 0
    best_d = float("inf")
    for idx, (a, y, p) in DISCRETE_ACTIONS.items():
        d = (a - accel) ** 2 + (y - yaw) ** 2 + (p - pitch) ** 2
        if d < best_d:
            best, best_d = idx, d
    return best


class PursuitPilot3D:
    """Simple deterministic demo pilot.

    It is intentionally not advertised as a trained combat policy. Its only job
    is to exercise the environment and make the browser demo move meaningfully.
    """

    def __init__(self, role: str, aggression: float = 1.0):
        if role not in {"red", "blue"}:
            raise ValueError("role must be red or blue")
        self.role = role
        self.aggression = max(0.2, min(2.0, float(aggression)))

    def act(self, env: UAVCombat3DEnv) -> int:
        own, target = (env.red, env.blue) if self.role == "red" else (env.blue, env.red)
        rel = (
            target.x - own.x,
            target.y - own.y,
            target.z - own.z,
        )
        desired_yaw, desired_pitch = yaw_pitch_from_vector(rel)
        yaw_err = angle_diff(desired_yaw, own.yaw)
        pitch_err = desired_pitch - own.pitch

        yaw_cmd = 0.0 if abs(yaw_err) < math.radians(5.0) else (1.0 if yaw_err > 0 else -1.0)
        pitch_cmd = 0.0 if abs(pitch_err) < math.radians(4.0) else (1.0 if pitch_err > 0 else -1.0)

        d = distance3(own.position, target.position)
        if d > env.config.attack_range_m * 1.4:
            accel_cmd = 1.0
        elif d < env.config.attack_range_m * 0.45:
            accel_cmd = -1.0
        else:
            accel_cmd = 0.0

        # Lightweight spherical obstacle avoidance. If a sphere sits close to
        # the current forward corridor, bias turn and altitude away from it.
        fx, fy, fz = own.forward
        for o in env.obstacles:
            rx, ry, rz = o.x - own.x, o.y - own.y, o.z - own.z
            along = rx * fx + ry * fy + rz * fz
            if along <= 0 or along > o.radius + 360.0:
                continue
            lateral_sq = max(0.0, rx * rx + ry * ry + rz * rz - along * along)
            clearance = math.sqrt(lateral_sq) - o.radius
            if clearance > 90.0:
                continue

            # Yaw away using a horizontal cross-product sign.
            cross_z = fx * ry - fy * rx
            yaw_cmd = -1.0 if cross_z > 0 else 1.0
            # Prefer climbing/dive away from the sphere centre.
            pitch_cmd = -1.0 if o.z > own.z else 1.0
            accel_cmd = -1.0
            break

        # When close to ceiling/floor, suppress commands that worsen clearance.
        margin = 180.0
        if own.z < margin and pitch_cmd < 0:
            pitch_cmd = 1.0
        elif own.z > env.config.arena_z_m - margin and pitch_cmd > 0:
            pitch_cmd = -1.0

        return quantize_action(accel_cmd, yaw_cmd, pitch_cmd)
