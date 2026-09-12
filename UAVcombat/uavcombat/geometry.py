from __future__ import annotations

import math
from dataclasses import dataclass


TAU = 2.0 * math.pi


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % TAU - math.pi


def distance(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(bx - ax, by - ay)


def bearing(ax: float, ay: float, bx: float, by: float) -> float:
    return math.atan2(by - ay, bx - ax)


def signed_bearing_error(ax: float, ay: float, heading: float, bx: float, by: float) -> float:
    return wrap_angle(bearing(ax, ay, bx, by) - heading)


def point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return distance(px, py, ax, ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = clamp(t, 0.0, 1.0)
    qx, qy = ax + t * abx, ay + t * aby
    return distance(px, py, qx, qy)


def line_intersects_circle(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, radius: float) -> bool:
    return point_segment_distance(cx, cy, ax, ay, bx, by) <= radius


@dataclass(slots=True)
class Vec2:
    x: float
    y: float

    @property
    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        n = self.norm
        if n < 1e-12:
            return Vec2(1.0, 0.0)
        return Vec2(self.x / n, self.y / n)
