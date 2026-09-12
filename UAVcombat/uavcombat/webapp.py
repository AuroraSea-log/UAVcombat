from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import re
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .config import UAVCombatConfig
from .env import UAVCombatEnv
from .policies import HeuristicPilot, TorchPolicy


class SimulationEngine:
    def __init__(self, seed: int = 0):
        self.lock = threading.RLock()
        self.config = UAVCombatConfig.thesis_default(seed=seed)
        # The visual console always exposes a user-selected random obstacle count.
        self.config.fixed_obstacles = False
        self.env = UAVCombatEnv(self.config)
        self.policy_dir = TemporaryDirectory(prefix="uavcombat_policies_")
        self.red_policy = self._default_policy("red")
        self.blue_policy = self._default_policy("blue")
        self.red_policy.reset(seed)
        self.blue_policy.reset(seed)
        self.running = True
        self.speed_multiplier = 1.0
        self.stop_event = threading.Event()
        self.last_heartbeat = time.monotonic()
        self._last_step_wall = 0.0
        self.thread = threading.Thread(target=self._loop, name="uavcombat-sim", daemon=True)
        self.thread.start()

    @staticmethod
    def _heuristic_policy(role: str) -> HeuristicPilot:
        if role == "red":
            return HeuristicPilot("red", aggressiveness=0.82, evasiveness=0.62, noise=0.025)
        return HeuristicPilot("blue", aggressiveness=0.75, evasiveness=0.86, noise=0.04)

    @staticmethod
    def _default_policy(role: str) -> Any:
        """Use the verified bundled policy when PyTorch is available.

        The portable visualizer can be shipped without PyTorch, so a missing or
        unreadable optional checkpoint must never prevent the simulator from
        starting. Both sides use the same verified policy with role-specific
        observations, which gives a symmetric and repeatable opening.
        """
        bundled = Path(__file__).resolve().parents[1] / "models" / "strategies" / "demo_actor.pt"
        if bundled.is_file():
            try:
                return TorchPolicy(bundled, "演示对抗策略", role)
            except Exception:
                pass
        return SimulationEngine._heuristic_policy(role)

    @staticmethod
    def _policy_label(policy: Any, fallback: str) -> dict[str, str]:
        if isinstance(policy, TorchPolicy):
            kind = f"实验 MLP · {policy.obs_dim} 维" if policy.experiment_format else "PyTorch .pt"
            return {"name": policy.name, "kind": kind}
        return {"name": fallback, "kind": "内置启发式"}

    @staticmethod
    def _copy_policy(policy: Any) -> Any:
        # Checkpoints are inexpensive to reload and this keeps independent batch
        # episodes from sharing a stateful model or RNG.
        if isinstance(policy, TorchPolicy):
            return TorchPolicy(policy.path, policy.name, policy.role)
        return copy.deepcopy(policy)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            now = time.monotonic()
            # One environment decision every ~90 ms at 1x. The simulated dt stays 0.25 s.
            interval = 0.09 / max(0.1, self.speed_multiplier)
            with self.lock:
                should_step = self.running and not self.env.result.done and now - self._last_step_wall >= interval
            if should_step:
                self.step_once()
                self._last_step_wall = now
            # Browser closed -> end portable pythonw process rather than leave it in background.
            if now - self.last_heartbeat > 18.0:
                self.stop_event.set()
                break
            time.sleep(0.012)

    def heartbeat(self) -> None:
        self.last_heartbeat = time.monotonic()

    def step_once(self) -> dict[str, Any]:
        with self.lock:
            if self.env.result.done:
                self.running = False
                return self.env.snapshot()
            ra = self.red_policy.act(self.env)
            ba = self.blue_policy.act(self.env)
            self.env.step(ra, ba)
            if self.env.result.done:
                self.running = False
            return self.env.snapshot()

    def reset(self, *, new_seed: int | None = None) -> dict[str, Any]:
        with self.lock:
            if new_seed is not None:
                self.config.seed = int(new_seed)
            self.env = UAVCombatEnv(self.config)
            self.red_policy.reset(self.config.seed)
            self.blue_policy.reset(self.config.seed)
            self.running = True
            self._last_step_wall = 0.0
            return self.state()

    def load_policy(self, side: str, filename: str, payload: bytes, display_name: str | None = None) -> dict[str, Any]:
        if side not in {"red", "blue"}:
            raise ValueError("策略阵营必须为 red 或 blue")
        if not filename.lower().endswith(".pt"):
            raise ValueError("只支持 .pt 策略文件")
        if not payload or len(payload) > 48 * 1024 * 1024:
            raise ValueError("策略文件为空或超过 48 MB")
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or f"{side}_policy.pt"
        destination = Path(self.policy_dir.name) / f"{side}_{time.time_ns()}_{safe_name}"
        destination.write_bytes(payload)
        try:
            policy = TorchPolicy(destination, (display_name or Path(filename).stem).strip()[:80], side)
            with self.lock:
                probe = self.env.clone()
            policy.act(probe)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        with self.lock:
            if side == "red":
                self.red_policy = policy
            else:
                self.blue_policy = policy
            self.red_policy.reset(self.config.seed)
            self.blue_policy.reset(self.config.seed)
            self.env = UAVCombatEnv(self.config)
            self.running = True
            return self.state()

    def restore_default_policy(self, side: str) -> dict[str, Any]:
        if side not in {"red", "blue"}:
            raise ValueError("策略阵营必须为 red 或 blue")
        with self.lock:
            if side == "red":
                self.red_policy = self._default_policy("red")
            else:
                self.blue_policy = self._default_policy("blue")
            self.red_policy.reset(self.config.seed)
            self.blue_policy.reset(self.config.seed)
            self.env = UAVCombatEnv(self.config)
            self.running = True
            return self.state()

    def run_batch(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        if not entries:
            raise ValueError("请至少填写一个种子")
        if len(entries) > 100:
            raise ValueError("单次最多测试 100 个种子")
        with self.lock:
            config = copy.deepcopy(self.config)
            red_template = self.red_policy
            blue_template = self.blue_policy
        rows: list[dict[str, Any]] = []
        for entry in entries:
            seed = int(entry.get("seed", 0))
            name = str(entry.get("name", "")).strip()[:80] or f"种子 {seed}"
            trial_config = copy.deepcopy(config)
            trial_config.seed = seed
            trial_config.seed_name = name
            env = UAVCombatEnv(trial_config)
            red_policy = self._copy_policy(red_template)
            blue_policy = self._copy_policy(blue_template)
            red_policy.reset(seed)
            blue_policy.reset(seed)
            while not env.result.done:
                env.step(red_policy.act(env), blue_policy.act(env))
            rows.append({
                "seed": seed,
                "name": name,
                "winner": env.result.winner,
                "reason": env.result.reason,
                "steps": env.step_count,
                "sim_time_s": round(env.step_count * trial_config.dt_s, 2),
            })
        totals = {
            "red": sum(row["winner"] == "red" for row in rows),
            "blue": sum(row["winner"] == "blue" for row in rows),
            "draw": sum(row["winner"] == "draw" for row in rows),
        }
        return {"rows": rows, "total": len(rows), "totals": totals, "strategies": {
            "red": self._policy_label(red_template, "我方内置策略"),
            "blue": self._policy_label(blue_template, "对手内置策略"),
        }}

    def apply_config(self, values: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.config.update_from_mapping(values)
            self.config.fixed_obstacles = False
            self.env = UAVCombatEnv(self.config)
            self.red_policy.reset(self.config.seed)
            self.blue_policy.reset(self.config.seed)
            self.running = True
            return self.state()

    def state(self) -> dict[str, Any]:
        with self.lock:
            s = self.env.snapshot()
            s["runtime"] = {"running": self.running, "speed_multiplier": self.speed_multiplier}
            s["strategies"] = {
                "red": self._policy_label(self.red_policy, "我方内置策略"),
                "blue": self._policy_label(self.blue_policy, "对手内置策略"),
            }
            return s


class AppHandler(BaseHTTPRequestHandler):
    server_version = "UAVcombat/0.1"

    @property
    def engine(self) -> SimulationEngine:
        return self.server.engine  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep the windowless EXE silent.
        return

    def _json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = min(int(self.headers.get("Content-Length", "0") or 0), 70 * 1024 * 1024)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            text = resources.files("uavcombat.static").joinpath("index.html").read_text(encoding="utf-8")
            data = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path in {"/static/drone-red.svg", "/static/drone-blue.svg"}:
            name = self.path.rsplit("/", 1)[-1]
            data = resources.files("uavcombat.static").joinpath(name).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/state":
            self.engine.heartbeat()
            self._json(self.engine.state())
        elif self.path == "/api/config":
            self._json(self.engine.config.to_dict())
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        body = self._read_json()
        if self.path == "/api/heartbeat":
            self.engine.heartbeat()
            self._json({"ok": True})
            return
        if self.path == "/api/config":
            try:
                self._json(self.engine.apply_config(body))
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            return
        if self.path == "/api/policy":
            try:
                encoded = str(body.get("data", ""))
                payload = base64.b64decode(encoded, validate=True)
                result = self.engine.load_policy(
                    str(body.get("side", "")),
                    str(body.get("filename", "")),
                    payload,
                    str(body.get("name", "")),
                )
                self._json(result)
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            return
        if self.path == "/api/policy/default":
            try:
                self._json(self.engine.restore_default_policy(str(body.get("side", ""))))
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            return
        if self.path == "/api/batch":
            try:
                raw_entries = body.get("entries", [])
                if not isinstance(raw_entries, list):
                    raise ValueError("种子列表格式不正确")
                self._json(self.engine.run_batch([item for item in raw_entries if isinstance(item, dict)]))
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            return
        if self.path == "/api/control":
            cmd = str(body.get("command", ""))
            if cmd == "play":
                self.engine.running = True
            elif cmd == "pause":
                self.engine.running = False
            elif cmd == "toggle":
                self.engine.running = not self.engine.running
            elif cmd == "step":
                self.engine.running = False
                self.engine.step_once()
            elif cmd == "reset":
                self.engine.reset()
            elif cmd == "new_seed":
                requested_seed = body.get("seed")
                new_seed = int(requested_seed) if requested_seed is not None else int(time.time_ns() % 2_000_000_000)
                self.engine.config.seed_name = str(body.get("seed_name", "")).strip()[:80] or f"随机种子 {new_seed}"
                self.engine.reset(new_seed=new_seed)
            elif cmd == "speed":
                self.engine.speed_multiplier = max(0.25, min(8.0, float(body.get("value", 1.0))))
            else:
                self._json({"ok": False, "error": "unknown command"}, 400)
                return
            self._json(self.engine.state())
            return
        if self.path == "/api/shutdown":
            self._json({"ok": True})
            self.engine.stop_event.set()
            threading.Thread(target=self.server.shutdown, daemon=True).start()  # type: ignore[attr-defined]
            return
        self.send_error(HTTPStatus.NOT_FOUND)


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, engine: SimulationEngine):
        super().__init__(addr, handler)
        self.engine = engine


def serve(host: str = "127.0.0.1", port: int = 0, *, open_browser: bool = True, seed: int = 0) -> int:
    engine = SimulationEngine(seed=seed)
    server = AppServer((host, port), AppHandler, engine)
    chosen_port = server.server_address[1]
    url = f"http://{host}:{chosen_port}/"
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url, new=1)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        engine.stop_event.set()
        server.server_close()
    return chosen_port


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="UAVcombat visualization server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    serve(args.host, args.port, open_browser=not args.no_browser, seed=args.seed)


if __name__ == "__main__":
    main()
