"""Mock server for development and unit tests without a GPU or downloaded checkpoints.

Emulates a live llama-server b12905 instance (/health, /metrics with llamacpp:* counters, /v1/models).
"""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import LLAMA_CPP_TAG, MODEL_ID, PRESETS, Config, compute_subagent_context
from .supervisor import LogBuffer


class MockEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.log = LogBuffer()
        self.state = "idle"
        self.preset = config.preset
        self.backend = "cuda" if "32g" in config.preset else "vulkan"
        self.context = config.effective_target_context(config.preset)
        self.kv_k, self.kv_v = config.effective_kv(config.preset)
        self.slots = config.slots
        self.subagent_context, self.subagent_fits = compute_subagent_context(
            self.context, self.slots, config.main_first
        )
        self.before_start = None
        self.message = ""
        self.error: dict | None = None
        self.warnings: list[str] = []
        self.preflight: list[dict] = []
        self.gpu_processes: list[dict] = []
        self.facts: dict = {"llama_build": LLAMA_CPP_TAG, "kv_tokens": self.context, "backend": f"{self.backend} (mock)"}
        self.clients: dict = {}
        self.external = False
        self.generation = 0
        self.started_at = 0.0
        self.ready_at = 0.0
        self._httpd: ThreadingHTTPServer | None = None
        self._t0 = time.time()
        self._prompt_new = 4200
        self._prompt_cached = 18500
        self._gen_tokens = 0
        self._drafts = 0
        self._draft_tokens = 0
        self._accepted = 0
        self._per_pos = [0] * 7
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sim_thread: threading.Thread | None = None

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "preset": self.preset,
            "backend": self.backend,
            "context": self.context,
            "kv_k": self.kv_k,
            "kv_v": self.kv_v,
            "slots": self.slots,
            "subagent_context": self.subagent_context,
            "subagent_fits": self.subagent_fits,
            "fit": {"context": self.context, "kv_gib": 0.83, "fixed_gib": 12.34, "needed_gib": 13.92,
                    "kv_k": self.kv_k, "kv_v": self.kv_v, "kv_downgraded": False},
            "message": self.message,
            "error": self.error,
            "warning": " · ".join(self.warnings) if self.warnings else None,
            "warnings": list(self.warnings),
            "preflight": list(self.preflight),
            "gpu_processes": list(self.gpu_processes),
            "facts": dict(self.facts),
            "clients": dict(self.clients),
            "external": self.external,
            "generation": self.generation,
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "command": ["llama-server", "--mock"],
        }

    def phases(self) -> list[dict]:
        return [{"key": "mock", "label": "Start mock llama-server", "status": "done", "typical": 1, "seconds": 0.2}]

    def refresh_clients(self, write: bool = False) -> dict:
        return self.clients

    def check_external(self) -> bool:
        return False

    def external_gone(self) -> None:
        self.state = "stopped"

    def mark_ready(self) -> None:
        self.state = "ready"
        self.ready_at = time.time()

    def start(self, preset_name: str | None = None, force: bool = False) -> bool:
        if self.before_start is not None:
            self.before_start()
        if preset_name and preset_name in PRESETS:
            self.preset = preset_name
        self.backend = "cuda" if "32g" in self.preset else "vulkan"
        self.context = self.config.effective_target_context(self.preset)
        self.kv_k, self.kv_v = self.config.effective_kv(self.preset)
        self.slots = self.config.slots
        self.subagent_context, self.subagent_fits = compute_subagent_context(
            self.context, self.slots, self.config.main_first
        )
        self.facts["kv_tokens"] = self.context
        self.facts["backend"] = f"{self.backend} (mock)"
        if self.state == "ready":
            return False
        self.generation += 1
        self.started_at = time.time()
        self._stop.clear()
        self._start_http()
        self.state = "ready"
        self.ready_at = time.time()
        self.log.add(f"=== Mock llama-server ready ({self.preset}, {self.backend}).", "step")
        self._sim_thread = threading.Thread(target=self._simulate, daemon=True)
        self._sim_thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.state = "stopped"
        self.message = "Stopped"
        with self._lock:
            httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()

    def shutdown(self) -> None:
        self.stop()

    def _simulate(self) -> None:
        tick = 0
        pace = 240 if "32g" in self.preset else 108
        while not self._stop.is_set():
            tick += 1
            if tick % 10 < 7:
                self._gen_tokens += pace
                drafts = 48 if "32g" in self.preset else 24
                self._drafts += drafts
                self._draft_tokens += drafts * 7
                rates = (0.86, 0.74, 0.62, 0.51, 0.42, 0.34, 0.27)
                for idx, r in enumerate(rates):
                    inc = int(round(drafts * r))
                    self._per_pos[idx] += inc
                    self._accepted += inc
            elif tick % 10 == 7:
                self._prompt_new += 1400
                self._prompt_cached += 18600
            self._stop.wait(1.0)

    def _render_metrics(self) -> str:
        elapsed = max(1.0, time.time() - self._t0)
        running = 1 if int(elapsed) % 10 < 7 else 0
        base_tps = 240.0 if "32g" in self.preset else 106.0
        pf_tps = 2900.0 if "32g" in self.preset else 780.0
        lines = [
            f"llamacpp:prompt_tokens_total {self._prompt_new}",
            f"llamacpp:prompt_tokens_cached_total {self._prompt_cached}",
            f"llamacpp:prompt_seconds_total {round(self._prompt_new / pf_tps, 3)}",
            f"llamacpp:tokens_predicted_total {self._gen_tokens}",
            f"llamacpp:tokens_predicted_seconds_total {round(self._gen_tokens / base_tps, 3)}",
            f"llamacpp:n_decode_total {max(1, self._drafts)}",
            f"llamacpp:n_tokens_max {min(self.context, 24500)}",
            f"llamacpp:spec_decode_num_drafts_total {self._drafts}",
            f"llamacpp:spec_decode_num_draft_tokens_total {self._draft_tokens}",
            f"llamacpp:spec_decode_num_accepted_tokens_total {self._accepted}",
            f"llamacpp:prompt_tokens_seconds {pf_tps}",
            f"llamacpp:predicted_tokens_seconds {round(base_tps + 10.0 * math.sin(elapsed), 1)}",
            f"llamacpp:requests_processing {running}",
            "llamacpp:requests_deferred 0",
        ]
        for idx, val in enumerate(self._per_pos):
            lines.append(f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{idx}"}} {val}')
        return "\n".join(lines) + "\n"

    def _start_http(self) -> None:
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/metrics":
                    body = engine._render_metrics().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/slots":
                    elapsed = max(1.0, time.time() - engine._t0)
                    running = int(elapsed) % 10 < 7
                    body = json.dumps([{
                        "id": 0,
                        "n_ctx": engine.context,
                        "speculative": True,
                        "is_processing": running,
                        "id_task": int(elapsed // 10) + 1,
                        "n_prompt_tokens": 22700,
                        "n_prompt_tokens_processed": 22700 if running else 0,
                        "n_prompt_tokens_cache": 18500 if running else 0,
                        "next_token": [{"n_decoded": engine._gen_tokens if running else 0, "n_remain": 512}],
                    }]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": MODEL_ID}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.config.api_port), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()


class MockGpuMonitor:
    def __init__(self, preset: str = "iq3-dflash2") -> None:
        self.preset = preset
        self.match = ""
        self.error: str | None = None
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.selection: dict | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _build_rows(self, dt: float = 0.0) -> list[dict]:
        is_5090 = "32g" in self.preset
        primary = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 5090 (Mock)" if is_5090 else "AMD Radeon RX 6800 XT (Mock)",
            "short_name": "RTX 5090 (Mock)" if is_5090 else "Radeon RX 6800 XT (Mock)",
            "vendor": "nvidia" if is_5090 else "amd",
            "discrete": True,
            "supported": True,
            "backend": "cuda" if is_5090 else "vulkan",
            "recommended_preset": "nvfp4-dflash2-32g" if is_5090 else "iq3-dflash2",
            "free_fit_preset": "nvfp4-dflash2-32g" if is_5090 else "iq3-dflash2",
            "fits_now": True,
            "role": "primary",
            "selected": True,
            "util": round(88.0 + 6.0 * math.sin(dt / 2.0), 1),
            "mem_used": 23800.0 if is_5090 else 13420.0,
            "mem_total": 32607.0 if is_5090 else 16384.0,
            "mem_free": 8807.0 if is_5090 else 2964.0,
            "power": round((310.0 if is_5090 else 215.0) + 18.0 * math.sin(dt / 3.0), 1),
            "power_limit": 400.0 if is_5090 else 300.0,
            "temp": round(66.0 + 2.0 * math.sin(dt / 5.0), 1),
            "fan": 45.0,
            "source": "mock",
            "t": round(time.time(), 3),
        }
        return [primary]

    def discover_now(self, timeout: float = 8.0) -> dict:
        rows = self._build_rows(0.0)
        card = rows[0]
        self.all_gpus = rows
        self.latest = card
        self.selection = {
            "card": card,
            "all_gpus": rows,
            "auto": not bool(self.match),
            "backend": card["backend"],
            "recommended_preset": card["recommended_preset"],
            "reason": f"Mock GPU: {card['short_name']} ({card['backend']})",
        }
        return self.selection

    def set_match(self, match: str) -> dict:
        self.match = match
        return self.discover_now()

    def start(self) -> None:
        self.discover_now()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            rows = self._build_rows(time.time() - t0)
            self.all_gpus = rows
            self.latest = rows[0]
            self._stop.wait(1.0)
