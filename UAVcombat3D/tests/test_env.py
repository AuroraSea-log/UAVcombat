import math
import unittest

from uavcombat3d.config import UAVCombat3DConfig, SphereObstacle
from uavcombat3d.env import UAVCombat3DEnv, UAVState3D, DISCRETE_ACTIONS
from uavcombat3d.geometry import line_segment_intersects_sphere


class EnvTests(unittest.TestCase):
    def test_default_obstacles(self):
        env = UAVCombat3DEnv(UAVCombat3DConfig(seed=7))
        self.assertEqual(len(env.obstacles), 5)
        for o in env.obstacles:
            self.assertGreaterEqual(o.radius, 140.0)
            self.assertLessEqual(o.radius, 240.0)

    def test_action_count(self):
        self.assertEqual(len(DISCRETE_ACTIONS), 27)
        self.assertEqual(DISCRETE_ACTIONS[0], (0.0, 0.0, 0.0))

    def test_attack_cone_in_3d(self):
        c = UAVCombat3DConfig(obstacle_count=0)
        env = UAVCombat3DEnv(c)
        env.red = UAVState3D(100, 100, 100, 100, 0.0, 0.0)
        env.blue = UAVState3D(500, 100, 100, 100, math.pi, 0.0)
        d, angle, valid = env.attack_geometry(env.red, env.blue)
        self.assertAlmostEqual(d, 400.0)
        self.assertAlmostEqual(angle, 0.0)
        self.assertTrue(valid)

        env.blue.z = 500
        _, angle, valid = env.attack_geometry(env.red, env.blue)
        self.assertGreater(math.degrees(angle), 28.0)
        self.assertFalse(valid)

    def test_line_sphere(self):
        self.assertTrue(line_segment_intersects_sphere((0,0,0),(10,0,0),(5,0,0),1))
        self.assertFalse(line_segment_intersects_sphere((0,0,0),(10,0,0),(5,5,0),1))

    def test_config_editable_obstacles(self):
        c = UAVCombat3DConfig()
        c.update_from_mapping({
            "obstacle_count": 8,
            "obstacle_radius_min_m": 90,
            "obstacle_radius_max_m": 150,
        })
        env = UAVCombat3DEnv(c)
        self.assertEqual(len(env.obstacles), 8)
        self.assertTrue(all(90 <= o.radius <= 150 for o in env.obstacles))


if __name__ == "__main__":
    unittest.main()
