from __future__ import annotations

import argparse
import copy
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import webbrowser
from urllib.parse import urlparse

from .config import UAVCombat3DConfig
from .env import UAVCombat3DEnv
from .policies import PursuitPilot3D


STATIC_DIR = Path(__file__).with_name("static")


class SimulationController:
    def __init__(self):
        self.config = UAVCombat3DConfig()
        self.env = UAVCombat3DEnv(self.config)
        self.red_policy = PursuitPilot3D("red", aggression=1.0)
        self.blue_policy = PursuitPilot3D("blue", aggression=0.95)
        self.running = False
        self.playback_rate = 2.0
        self.target_fps = 60
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        previous = time.perf_counter()
        accumulator = 0.0
        while not self.stop_event.is_set():
            now = time.perf_counter()
            elapsed, previous = min(now - previous, 0.25), now
            with self.lock:
                if self.running and not self.env.result.done:
                    accumulator += elapsed * self.playback_rate
                    while accumulator >= self.env.config.dt_s and self.running:
                        accumulator -= self.env.config.dt_s
                        self._step_unlocked()
                        if self.env.result.done:
                            self.running = False
                else:
                    accumulator = 0.0
            self.stop_event.wait(0.005)

    def _step_unlocked(self):
        ra = self.red_policy.act(self.env)
        ba = self.blue_policy.act(self.env)
        self.env.step(ra, ba)

    def step(self):
        with self.lock:
            if not self.env.result.done:
                self._step_unlocked()

    def reset(self, *, new_scene: bool = False):
        with self.lock:
            config = copy.deepcopy(self.env.config)
            if new_scene:
                config.seed = (config.seed + 1) % 2147483648
            candidate = UAVCombat3DEnv(config)
            self.running = False
            self.env, self.config = candidate, candidate.config

    def update_config(self, values: dict):
        with self.lock:
            config = copy.deepcopy(self.env.config)
            config.update_from_mapping(values)
            candidate = UAVCombat3DEnv(config)
            self.running = False
            self.env, self.config = candidate, candidate.config

    def snapshot(self):
        with self.lock:
            data = self.env.snapshot()
            data["runtime"] = {
                "running": self.running,
                "playback_rate": self.playback_rate, "target_fps": self.target_fps,
            }
            return data


CTRL = SimulationController()


class Handler(BaseHTTPRequestHandler):
    server_version = "UAVcombat3D/0.1"

    def log_message(self, format, *args):
        # Keep console readable: only non-state requests are logged.
        if "/api/state" not in str(args):
            super().log_message(format, *args)

    def _send_json(self, obj, status=HTTPStatus.OK):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            return self._send_json(CTRL.snapshot())
        if path == "/api/config":
            return self._send_json(CTRL.snapshot()["config"])
        if path in {"/", "/index.html"}:
            return self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
        if path in {"/params.js", "/engine.js"}:
            return self._send_file(STATIC_DIR / path[1:], "application/javascript; charset=utf-8")
        return self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/config":
                CTRL.update_config(body)
                return self._send_json(CTRL.snapshot())
            if path == "/api/control":
                action = str(body.get("action", ""))
                if action == "play":
                    with CTRL.lock:
                        if CTRL.env.result.done:
                            CTRL.env.reset(seed=CTRL.env.config.seed)
                        CTRL.running = True
                elif action == "pause":
                    with CTRL.lock:
                        CTRL.running = False
                elif action == "toggle":
                    with CTRL.lock:
                        if CTRL.env.result.done:
                            CTRL.env.reset(seed=CTRL.env.config.seed)
                            CTRL.running = True
                        else:
                            CTRL.running = not CTRL.running
                elif action == "step":
                    with CTRL.lock:
                        CTRL.running = False
                    CTRL.step()
                elif action == "reset":
                    CTRL.reset(new_scene=False)
                elif action == "new_scene":
                    CTRL.reset(new_scene=True)
                elif action == "speed":
                    rate = float(body.get("value", 2.0))
                    if not math.isfinite(rate):
                        raise ValueError("Invalid playback rate")
                    with CTRL.lock:
                        CTRL.playback_rate = max(0.25, min(8.0, rate))
                elif action == "fps":
                    fps = int(body.get("value", 60))
                    with CTRL.lock:
                        CTRL.target_fps = max(10, min(240, fps))
                else:
                    return self._send_json({"error": f"unknown action: {action}"}, HTTPStatus.BAD_REQUEST)
                return self._send_json(CTRL.snapshot())
            return self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:
            return self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def _send_file(self, path: Path, content_type: str):
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="UAVcombat3D local browser console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"UAVcombat3D running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        CTRL.stop_event.set()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
