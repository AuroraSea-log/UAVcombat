import unittest
from uavcombat3d.config import UAVCombat3DConfig
from uavcombat3d.env import UAVCombat3DEnv

class ConfigTests(unittest.TestCase):
    def test_all_fields_roundtrip(self):
        c = UAVCombat3DConfig()
        c.update_from_mapping(c.to_dict())
        c.update_from_mapping(dict(dt_s=.1, min_speed_mps=300, max_speed_mps=301,
                                   max_accel_mps2=120, obstacle_gap_m=30,
                                   spawn_margin_m=100, spawn_obstacle_clearance_m=30,
                                   collision_distance_m=20, trail_length=50))
        env = UAVCombat3DEnv(c)
        self.assertTrue(300 <= env.red.speed <= 301)
        self.assertEqual(env.config.dt_s, .1)
        self.assertEqual(env.config.trail_length, 50)

    def test_invalid_update_is_atomic(self):
        for values in [dict(seed=9, obstacle_radius_min_m=400), dict(dt_s=0),
                       dict(obstacle_count=1.5), dict(max_speed_mps=float('nan')),
                       dict(min_speed_mps=240), dict(obstacle_bounce='false')]:
            c = UAVCombat3DConfig()
            before = c.to_dict()
            with self.assertRaises(ValueError):
                c.update_from_mapping(values)
            self.assertEqual(c.to_dict(), before)

    def test_zero_and_impossible_obstacles(self):
        self.assertEqual(UAVCombat3DEnv(UAVCombat3DConfig(obstacle_count=0)).obstacles, [])
        with self.assertRaises(ValueError):
            UAVCombat3DEnv(UAVCombat3DConfig(arena_x_m=600, arena_y_m=600, arena_z_m=600,
                obstacle_count=40, obstacle_radius_min_m=100, obstacle_radius_max_m=100,
                obstacle_gap_m=1000))
