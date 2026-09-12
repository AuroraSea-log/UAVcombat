"""Contract tests against the actual experiment code and exported weights.

Run with EXPERIMENT_ROOT pointing at the experimental repository.
"""
import base64
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import torch
except ImportError:
    torch = None

from uavcombat.config import ObstacleConfig, UAVCombatConfig
from uavcombat.env import DISCRETE_ACTIONS, UAVCombatEnv, UAVState
from uavcombat.experiment_bridge import EXPERIMENT_TO_UI, experiment_observation
from uavcombat.policies import TorchPolicy
from uavcombat.webapp import AppHandler, AppServer, SimulationEngine

ROOT = Path(os.environ.get("EXPERIMENT_ROOT", "__missing_experiment__"))
AVAILABLE = torch is not None and (ROOT / "experiments/run_chapter4_reward_shaping_torch.py").exists()
if AVAILABLE:
    sys.path.insert(0, str(ROOT))
    from experiments.run_chapter4_reward_shaping_torch import BatchedUAVCombatEnv, ExperimentConfig, MLP
    from tools.import_exported_policy import ExportedPolicy


@unittest.skipUnless(AVAILABLE, "Set EXPERIMENT_ROOT for integration tests")
class PolicyBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = ROOT / "exports/importable_policies"
        cls.manifest = json.loads((cls.folder / "manifest.json").read_text(encoding="utf-8"))
        cls.sample = cls.folder / cls.manifest["policies"][0]["file"]

    def test_features_match_source_observe_both_sides(self):
        largest_error = 0.
        for seed in range(10):
            cfg = ExperimentConfig(obstacle_count=6, attack_range=2., attack_half_angle_deg=22.)
            source = BatchedUAVCombatEnv(1, torch.device("cpu"), cfg, seed=seed)
            # Deliberately different UI weapon/speed settings must not change
            # the feature normalization used to train the imported policy.
            c = UAVCombatConfig(seed=seed, fixed_obstacles=False, obstacle_count=6,
                                attack_range_m=800., attack_half_angle_deg=45., max_speed_mps=300.)
            env = UAVCombatEnv(c)
            # Nonzero speeds test velocity normalization; near states exercise lock flags.
            source.blue_speed.fill_(.9)
            source.red_speed.fill_(.3)
            if seed < 4:
                source.blue_x.fill_(3.)
                source.blue_y.fill_(3.)
                source.red_x.fill_(4.)
                source.red_y.fill_(3.)
                source.blue_heading.fill_(0.)
                source.red_heading.fill_(math.pi)
                source.obstacles[:, :, :2].fill_(12.)
                if seed == 1:  # inside UI range, outside training range
                    source.red_x.fill_(5.5)
                elif seed == 2:  # inside UI angle, outside training angle
                    source.blue_heading.fill_(math.radians(30.))
                elif seed == 3:  # obstacle occludes an otherwise valid lock
                    source.obstacles[0, 0, :2] = torch.tensor([3.5, 3.])
            if seed == 4:  # heading away: closing speed must be negative
                source.blue_heading.fill_(math.pi)
                source.red_heading.fill_(0.)
            for side in ("red", "blue"):
                setattr(env, side, UAVState(
                    float(getattr(source, side + "_x")[0]) * 200,
                    float(getattr(source, side + "_y")[0]) * 200,
                    float(getattr(source, side + "_speed")[0]) * 200,
                    float(getattr(source, side + "_heading")[0]),
                ))
            env.obstacles = [ObstacleConfig(*[float(v) * 200 for v in o]) for o in source.obstacles[0]]
            for side in ("red", "blue"):
                expected = source.observe(side)[0]
                actual = torch.tensor(experiment_observation(env, side, 6))
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                largest_error = max(largest_error, float((actual - expected).abs().max()))
        print(f"Source observation parity: max error {largest_error:.3g}")

    def test_action_mapping_preserves_all_commands(self):
        from uav_infocombat_2d.actions import ACTION_COMMANDS
        for source_id, ui_id in enumerate(EXPERIMENT_TO_UI):
            command = ACTION_COMMANDS[source_id]
            self.assertEqual(DISCRETE_ACTIONS[ui_id], (command.accel, command.turn))

    def test_legacy_blue_view_swaps_all_role_features(self):
        env = UAVCombatEnv()
        env.red_lock, env.blue_lock = 1, 2
        swapped = copy.deepcopy(env)
        swapped.red, swapped.blue = env.blue, env.red
        swapped.red_lock, swapped.blue_lock = env.blue_lock, env.red_lock
        self.assertEqual(env.observation33("blue"), swapped.observation33("red"))

    def test_all_exports_equal_original_and_run_on_both_sides(self):
        cache = {}
        c = UAVCombatConfig(fixed_obstacles=False, obstacle_count=6)
        env = UAVCombatEnv(c)
        for row in self.manifest["policies"]:
            path = self.folder / row["file"]
            source_path = ROOT / row["source_checkpoint"]
            if source_path not in cache:
                cache[source_path] = torch.load(source_path, map_location="cpu", weights_only=True)
            original = cache[source_path]["attack_policy_state_dicts"][row["attack"]]
            exported = torch.load(path, map_location="cpu", weights_only=True)
            for key in original:
                self.assertTrue(torch.equal(original[key], exported["state_dict"][key]), row["file"])
            source_net = MLP(row["obs_dim"], 9, int(exported["hidden"]))
            source_net.load_state_dict(original)
            source_net.eval()
            experiment_api = ExportedPolicy(path)
            actions = []
            for role in ("red", "blue"):
                policy = TorchPolicy(path, role=role)
                obs = torch.tensor(experiment_observation(env, role, 6)).unsqueeze(0)
                with torch.inference_mode():
                    expected = source_net(obs)
                    torch.testing.assert_close(policy.net(obs), expected, rtol=0., atol=0.)
                original_action = int(expected.argmax(-1).item())
                self.assertEqual(experiment_api.select_action(obs[0]), original_action)
                self.assertEqual(policy.act(env), EXPERIMENT_TO_UI[original_action])
                actions.append(policy.act(env))
            trial = env.clone()
            trial.step(*actions)
            self.assertEqual(trial.step_count, 1)
        print(f"All {len(self.manifest['policies'])} exports: identical weights/logits; both-side inference passed")

    def test_explicit_experiment_33d_is_not_legacy_33d(self):
        from tempfile import TemporaryDirectory
        data = torch.load(self.sample, map_location="cpu", weights_only=True)
        data["obs_dim"] = 33
        data["state_dict"] = MLP(33, 9, 128).state_dict()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "two_slots.pt"
            torch.save(data, path)
            policy = TorchPolicy(path)
            self.assertTrue(policy.experiment_format)
            self.assertEqual(policy.experiment_slots, 2)
            self.assertIn(policy.act(UAVCombatEnv()), range(9))

    def test_policy_passes_training_parameters_to_adapter(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        data = torch.load(self.sample, map_location="cpu", weights_only=True)
        data["source_config"].update(attack_range=1.4, attack_half_angle_deg=17., max_speed=.8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "parameters.pt"
            torch.save(data, path)
            with patch("uavcombat.experiment_bridge.experiment_observation", wraps=experiment_observation) as bridge:
                TorchPolicy(path, role="blue").act(UAVCombatEnv())
            self.assertEqual(bridge.call_args.args[1], "blue")
            self.assertEqual(bridge.call_args.kwargs["source_attack_range"], 1.4)
            self.assertEqual(bridge.call_args.kwargs["source_attack_half_angle_deg"], 17.)
            self.assertEqual(bridge.call_args.kwargs["source_max_speed"], .8)

    def test_http_import_step_batch_and_failed_import_is_atomic(self):
        engine = SimulationEngine()
        engine.stop_event.set()
        engine.thread.join(timeout=2)
        server = AppServer(("127.0.0.1", 0), AppHandler, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def post(path, body):
            req = Request(f"http://127.0.0.1:{server.server_port}" + path,
                          json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urlopen(req, timeout=30) as response:
                return json.load(response)
        try:
            payload = base64.b64encode(self.sample.read_bytes()).decode()
            for side in ("red", "blue"):
                state = post("/api/policy", {"side": side, "filename": self.sample.name, "data": payload})
                self.assertIn("53", state["strategies"][side]["kind"])
            self.assertEqual(engine.red_policy.role, "red")
            self.assertEqual(engine.blue_policy.role, "blue")
            self.assertEqual(engine._copy_policy(engine.blue_policy).role, "blue")
            post("/api/control", {"command": "pause"})
            post("/api/control", {"command": "step"})
            self.assertEqual(engine.env.step_count, 1)
            out = post("/api/batch", {"entries": [{"seed": 0}, {"seed": 1}]})
            self.assertEqual(out["total"], 2)
            self.assertEqual(sum(out["totals"].values()), 2)
            old_policy = engine.red_policy
            for bad in ({"importable": False}, {"attack_policy_state_dicts": {}},
                        {"state_dict": MLP(53, 9, 128).state_dict()},
                        {**torch.load(self.sample, weights_only=True), "action_dim": 10}):
                data = io.BytesIO()
                torch.save(bad, data)
                with self.assertRaises(HTTPError) as error:
                    post("/api/policy", {"side": "red", "filename": "bad.pt",
                                        "data": base64.b64encode(data.getvalue()).decode()})
                self.assertEqual(error.exception.code, 400)
                self.assertIs(engine.red_policy, old_policy)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            engine.policy_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
