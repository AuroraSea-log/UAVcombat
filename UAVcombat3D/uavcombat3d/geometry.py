from __future__ import annotations

import math
from typing import Iterable

Vec3 = tuple[float, float, float]


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(target: float, current: float) -> float:
    return wrap_angle(target - current)


def add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def mul(a: Vec3, s: float) -> Vec3:
    return a[0] * s, a[1] * s, a[2] * s


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a: Vec3) -> float:
    return math.sqrt(max(0.0, dot(a, a)))


def normalize(a: Vec3, fallback: Vec3 = (1.0, 0.0, 0.0)) -> Vec3:
    n = norm(a)
    if n < 1e-12:
        return fallback
    return a[0] / n, a[1] / n, a[2] / n


def distance3(a: Vec3, b: Vec3) -> float:
    return norm(sub(a, b))


def forward_vector(yaw: float, pitch: float) -> Vec3:
    cp = math.cos(pitch)
    return cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)


def yaw_pitch_from_vector(v: Vec3) -> tuple[float, float]:
    x, y, z = v
    yaw = math.atan2(y, x)
    pitch = math.atan2(z, max(1e-12, math.hypot(x, y)))
    return yaw, pitch


def angle_between(a: Vec3, b: Vec3) -> float:
    aa = normalize(a)
    bb = normalize(b)
    return math.acos(clamp(dot(aa, bb), -1.0, 1.0))


def reflect(v: Vec3, normal: Vec3) -> Vec3:
    n = normalize(normal)
    k = 2.0 * dot(v, n)
    return v[0] - k * n[0], v[1] - k * n[1], v[2] - k * n[2]


def point_segment_distance3(p: Vec3, a: Vec3, b: Vec3) -> float:
    ab = sub(b, a)
    den = dot(ab, ab)
    if den < 1e-12:
        return distance3(p, a)
    t = clamp(dot(sub(p, a), ab) / den, 0.0, 1.0)
    closest = add(a, mul(ab, t))
    return distance3(p, closest)


def line_segment_intersects_sphere(
    a: Vec3,
    b: Vec3,
    center: Vec3,
    radius: float,
    *,
    endpoint_epsilon: float = 1e-6,
) -> bool:
    """Return True if the segment interior intersects a sphere.

    The tiny endpoint exclusion avoids treating an object exactly tangent to a
    UAV point as a line-of-sight blocker.
    """
    ab = sub(b, a)
    den = dot(ab, ab)
    if den < 1e-12:
        return False
    t = dot(sub(center, a), ab) / den
    if t <= endpoint_epsilon or t >= 1.0 - endpoint_epsilon:
        return False
    t = clamp(t, 0.0, 1.0)
    closest = add(a, mul(ab, t))
    return distance3(closest, center) <= radius
