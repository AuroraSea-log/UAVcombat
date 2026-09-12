import math

from uavcombat import THESIS_OBSTACLES, UAVCombatConfig, UAVCombatEnv, UAVState
from uavcombat.webapp import SimulationEngine


def test_thesis_defaults():
    c = UAVCombatConfig.thesis_default()
    assert c.arena_width_m == 3000.0
    assert c.dt_s == 0.25
    assert c.min_speed_mps == 30.0 and c.max_speed_mps == 240.0
    assert c.max_accel_mps2 == 100.0
    assert math.isclose(c.max_turn_rate_rad_s, math.pi / 2)
    assert c.attack_range_m == 450.0
    assert c.attack_half_angle_deg == 28.0
    assert c.lock_steps_required == 3
    assert c.max_steps == 260


def test_fixed_obstacles_and_reproducible_reset():
    a = UAVCombatEnv(UAVCombatConfig.thesis_default(seed=11))
    b = UAVCombatEnv(UAVCombatConfig.thesis_default(seed=11))
    assert [(o.x, o.y, o.radius) for o in a.obstacles] == [(o.x, o.y, o.radius) for o in THESIS_OBSTACLES]
    assert (a.red.x, a.red.y, a.red.speed, a.red.heading) == (b.red.x, b.red.y, b.red.speed, b.red.heading)
    assert (a.blue.x, a.blue.y, a.blue.speed, a.blue.heading) == (b.blue.x, b.blue.y, b.blue.speed, b.blue.heading)


def test_observation_is_33_dimensional():
    env = UAVCombatEnv(UAVCombatConfig.thesis_default(seed=2))
    assert len(env.observation33()) == 33


def test_lock_requires_three_steps():
    c = UAVCombatConfig.thesis_default(seed=0)
    c.fixed_obstacles = False
    c.obstacle_count = 0
    env = UAVCombatEnv(c)
    env.red = UAVState(1000, 1500, 30, 0)
    env.blue = UAVState(1300, 1500, 30, 0)
    env.red_lock = env.blue_lock = 0
    env.red_trail = [(env.red.x, env.red.y)]
    env.blue_trail = [(env.blue.x, env.blue.y)]
    # Equal speeds and headings keep the target 300 m ahead of R.
    for k in range(2):
        _, _, done, _, _ = env.step(0, 0)
        assert not done
        assert env.red_lock == k + 1
    _, reward, done, _, info = env.step(0, 0)
    assert done and info["winner"] == "red" and reward == 1.0


def test_out_of_bounds_loses():
    c = UAVCombatConfig.thesis_default(seed=0)
    c.fixed_obstacles = False
    c.obstacle_count = 0
    env = UAVCombatEnv(c)
    env.red = UAVState(2995, 1500, 240, 0)
    env.blue = UAVState(1500, 1000, 30, math.pi)
    _, reward, done, _, info = env.step(0, 0)
    assert done and info["winner"] == "blue" and info["reason"] == "red_out_of_bounds"
    assert reward == -1.0


def test_visual_console_uses_selected_random_obstacle_count():
    engine = SimulationEngine(seed=9)
    try:
        engine.running = False
        assert not engine.config.fixed_obstacles
        state = engine.apply_config({"obstacle_count": 7})
        assert not engine.config.fixed_obstacles
        assert len(state["obstacles"]) == 7
    finally:
        engine.stop_event.set()
        engine.thread.join(timeout=2)
        engine.policy_dir.cleanup()
