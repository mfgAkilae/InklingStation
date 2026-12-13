"""Inkling Station: dashboard HTTP API, pollers, standalone app window lifecycle, self-install and CLI entry point.

At startup, automatically discovers all physical GPUs (NVIDIA, AMD, Intel), determines which GPU is relevant,
resolves the optimal backend (CUDA 13.5 on NVIDIA, Vulkan/ROCm on AMD) and preset, and serves a live dashboard
matching Qwen Station.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, clients, installer, metrics, provision, settings, updater
from .config import (
    ARTIFACTS,
    CONTEXT_CHOICES,
    DRAFT_SAMPLING_MODES,
    KV_CACHE_CHOICES,
    LLAMA_CPP_TAG,
    LOCAL_HOST,
    MODEL_ID,
    MODEL_SUBTITLE,
    MODEL_TITLE,
    NATIVE_MAX_CONTEXT,
    PRESETS,
    SUBAGENT_MODEL_ID,
    VALID_BACKENDS,
    VALID_REASONING_EFFORTS,
    Config,
    data_dir,
    fit_context,
    load_config,
    resolve_backend,
    resource_path,
    save_settings,
    settings_path,
    tailored_catalog,
)
from .gpu import GpuMonitor, query_once, select_relevant_gpu
from .mock import MockEngine, MockGpuMonitor
from .setup import Setup, uninstall_message
from .supervisor import Supervisor, build_command, http_get, resolve_ggml_device

LOG = logging.getLogger("inkling-station")
SAMPLE_SECONDS = 1.0
HISTORY = 1800  # 30 minutes
MAX_BODY = 64 * 1024
OTHER_BROWSERS = ("firefox", "zen-browser", "epiphany", "xdg-open")


class Station:
    def __init__(self, config: Config, supervisor=None, gpu_monitor=None) -> None:
        self.config = config
        self.token = secrets.token_urlsafe(24)
        self.supervisor = supervisor or (MockEngine(config) if config.mock else Supervisor(config))
        self.supervisor.before_start = self.apply_pending
        self.setup = Setup(config, self.supervisor.log)
        self.setup.on_done = self._on_setup_done
        self.updater = updater.Updater(config, self.supervisor.log)
        self.auto_setup = False
        self.setup_location = ""
        self._switch_lock = threading.Lock()
        self._switch_autostart = False
        self._switching_to = ""
        self._mock_installed: set[str] = {config.preset, "nvfp4-dflash2-32g", "q4xl-dflash2-32g"}
        self.gpu = gpu_monitor or (
            MockGpuMonitor(config.preset)
            if config.mock
            else GpuMonitor(config.gpu_match, requested_backend=config.backend, vision=config.vision)
        )
        self.tracker = metrics.Tracker(context_limit=config.effective_target_context(config.preset))
        self.samples: deque[dict] = deque(maxlen=HISTORY)
        self.metrics_error: str | None = None
        self.quit_event = threading.Event()
        self.started = time.time()
        self.last_poll = 0.0
        self.bye_at = 0.0
        self.window_opened_at = 0.0
        self.browser: subprocess.Popen | None = None
        self.browser_tracked: bool | None = None
        self._generation = -1
        self._metric_failures = 0
        self._lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self.settings_file = Path(config.config_path) if config.config_path else settings_path()
        self.pending: dict = {}
        self.after_restart: dict = {}
        self.httpd: ThreadingHTTPServer | None = None

    # ---- polling -----------------------------------------------------------------

    def start_background(self) -> None:
        self.gpu.start()
        threading.Thread(target=self._poll_loop, name="poller", daemon=True).start()
        if not self.config.mock:
            threading.Thread(target=self._update_loop, name="updater", daemon=True).start()

    def _update_loop(self) -> None:
        if self.quit_event.wait(updater.STARTUP_CHECK_DELAY_SECONDS):
            return
        while not self.quit_event.is_set():
            if self.config.check_updates:
                self.updater.check_sync(manual=False)
            if self.quit_event.wait(updater.CHECK_INTERVAL_SECONDS):
                return

    def _poll_loop(self) -> None:
        tick = 0
        while not self.quit_event.is_set():
            started = time.time()
            try:
                self.poll_once(tick)
            except Exception:
                LOG.exception("poll tick failed")
            tick += 1
            self.quit_event.wait(max(0.05, SAMPLE_SECONDS - (time.time() - started)))

    def poll_once(self, tick: int = 0) -> None:
        sup = self.supervisor
        state = sup.state
        host = LOCAL_HOST if self.config.bind_host in (LOCAL_HOST, "0.0.0.0") else self.config.bind_host
        base = f"http://{host}:{self.config.api_port}"
        api_key = self.config.api_key
        if sup.generation != self._generation:
            self._generation = sup.generation
            self.tracker.reset(context_limit=sup.context)
            self._metric_failures = 0
        live = None
        if state == "starting" and tick % 2 == 0:
            try:
                if http_get(f"{base}/health", timeout=1.5, api_key=api_key)[0] == 200:
                    sup.mark_ready()
            except (OSError, urllib.error.URLError):
                pass
        elif state == "ready":
            try:
                status, body = http_get(f"{base}/metrics", timeout=2.0, api_key=api_key)
                if status != 200:
                    raise OSError(f"HTTP {status}")
                parsed = metrics.parse_prometheus(body.decode("utf-8", "replace"))
                slots = None
                try:
                    s_status, s_body = http_get(f"{base}/slots", timeout=1.0, api_key=api_key)
                    if s_status == 200:
                        s_parsed = json.loads(s_body.decode("utf-8", "replace"))
                        if isinstance(s_parsed, list):
                            slots = s_parsed
                except (OSError, urllib.error.URLError, ValueError):
                    slots = None
                slot_log = sup.live_slot() if hasattr(sup, "live_slot") else None
                live = self.tracker.update(metrics.extract(parsed), slots=slots, slot_log=slot_log)
                self.metrics_error = None
                self._metric_failures = 0
            except (OSError, urllib.error.URLError, ValueError) as exc:
                self._metric_failures += 1
                self.metrics_error = f"/metrics does not respond: {exc}"
                if sup.external and self._metric_failures >= 5:
                    sup.log.add("The server started elsewhere no longer responds.", "warn")
                    sup.external_gone()
        card = self.gpu.latest
        fresh = card is not None and time.time() - card.get("t", 0) < 8
        sample = {
            "t": round(time.time(), 3),
            "tps": live["tps"] if live else None,
            "running": live["running"] if live else None,
            "kv": live["kv"] if live else None,
            "util": card["util"] if fresh else None,
            "vram": card["mem_used"] if fresh else None,
            "power": card["power"] if fresh else None,
            "temp": card["temp"] if fresh else None,
        }
        with self._lock:
            self.samples.append(sample)

    # ---- GPU selection -----------------------------------------------------------

    def apply_gpu_selection(self, sel: dict, *, recheck: bool = False) -> None:
        """Apply a GPU discovery result to supervisor/setup and log it cleanly."""
        card = sel.get("card")
        backend = sel.get("backend") or resolve_backend(self.config.backend, card)
        preset = self.config.preset
        if not self.config.preset_explicit and card is not None:
            preset = sel.get("recommended_preset") or preset
            self.config.preset = preset
        self.supervisor.preset = preset
        self.supervisor.context = self.config.effective_target_context(preset)
        self.supervisor.kv_k, self.supervisor.kv_v = self.config.effective_kv(preset)
        self.supervisor.backend = backend
        if hasattr(self.supervisor, "facts") and isinstance(self.supervisor.facts, dict):
            self.supervisor.facts["backend"] = backend
        self.setup.preset = preset
        self.setup.backend = backend
        self.setup.gpu_selection = sel
        if sel.get("reason"):
            self.supervisor.log.add(f"=== Startup GPU detection: {sel['reason']}", "step")
        if recheck and not self.config.mock:
            self.setup.state = "checking"
            threading.Thread(
                target=self.setup.check,
                args=(preset, sel),
                name="setup-check",
                daemon=True,
            ).start()

    def select_gpu(self, gpu_match: str) -> dict:
        """Switch between Auto (relevant GPU) and a specific GPU from the dashboard."""
        match = (gpu_match or "").strip()
        self.config.gpu_match = match
        # When switching GPUs, allow auto-picking the optimal preset tier for the new GPU's VRAM
        self.config.preset_explicit = False
        save_settings({"gpu_match": match})
        sel = self.gpu.set_match(match)
        self.apply_gpu_selection(sel, recheck=True)
        return {
            "ok": True,
            "gpu_match": match,
            "selected": sel["card"]["name"] if sel.get("card") else None,
            "backend": sel.get("backend"),
            "preset": self.config.preset,
            "reason": sel.get("reason", ""),
        }

    # ---- state for the dashboard -------------------------------------------------

    def state_json(self, since: float = 0.0, log_seq: int = 0, request_seq: int = 0) -> dict:
        sup = self.supervisor
        snap = sup.snapshot()
        ready = snap["state"] == "ready"
        with self._lock:
            samples = [s for s in self.samples if s["t"] > since]
        card = self.gpu.latest
        sel = self.gpu.selection or self.setup.gpu_selection
        catalog_card = card or (sel.get("card") if sel else None)
        preset_key = snap["preset"]
        preset = PRESETS[preset_key]
        setup_snap = self.setup.snapshot()
        resolved_backend = snap.get("backend") or self.setup.backend or resolve_backend(self.config.backend, catalog_card)
        models_dir = Path(self.setup.location) if self.setup.location else self.config.resolved_models_dir()
        catalog = tailored_catalog(
            catalog_card,
            resolved_backend,
            models_dir=None if self.config.mock else models_dir,
            vision=self.config.vision,
            spec_enabled=self.config.spec_enabled,
        )
        downloading_active = setup_snap.get("state") == "running"
        dl_preset = setup_snap.get("preset") or self.config.preset
        dl_progress: list[int] | None = None
        if downloading_active:
            done_b, total_b = 0, 0
            for st in setup_snap.get("steps", []):
                if st.get("id") in ("target", "drafter") and st.get("progress"):
                    done_b += int(st["progress"][0] or 0)
                    total_b += int(st["progress"][1] or 0)
            if total_b > 0:
                dl_progress = [done_b, total_b]
        switching_to = self._switching_to
        for item in catalog:
            if self.config.mock:
                item["installed"] = item["id"] in self._mock_installed
            is_dl = bool(downloading_active and dl_preset == item["id"])
            item["active"] = item["id"] == preset_key
            item["switching"] = switching_to == item["id"]
            item["downloading"] = is_dl
            item["progress"] = dl_progress if is_dl else None
        with self._settings_lock:
            pending_keys = sorted(self.pending)
        return {
            "now": round(time.time(), 3),
            "station": {
                "version": __version__,
                "llama_cpp_tag": LLAMA_CPP_TAG,
                "backend": resolved_backend,
                "mock": self.config.mock,
                "packaged": installer.is_packaged(),
                "close_action": self.config.close_action,
                "lan": self.config.shared,
                "vision": self.config.vision,
                "spec_enabled": self.config.spec_enabled,
                "reasoning_effort": self.config.reasoning_effort,
                "window_poll_age": round(time.time() - self.last_poll, 1) if self.last_poll else None,
            },
            "model": {
                "id": MODEL_ID,
                "title": MODEL_TITLE,
                "preset_title": preset["title"],
                "preset_short": preset.get("short") or preset["title"].split(" · ")[0],
                "subtitle": MODEL_SUBTITLE,
                "context": snap["context"],
                "context_target": self.config.effective_target_context(preset_key),
                "max_seqs": snap.get("slots", self.config.slots),
                "slots": snap.get("slots", self.config.slots),
                "subagent_id": SUBAGENT_MODEL_ID,
                "subagent_context": snap.get("subagent_context", 0),
                "subagent_fits": snap.get("subagent_fits", False),
                "ram_cache_gib": self.config.ram_cache_gib,
                "draft_tokens": self.config.effective_draft_tokens(preset_key),
                "draft_sampling": self.config.draft_sampling,
                "spec_type": preset["spec_type"] if self.config.spec_enabled else "none",
                "kv_k": snap["kv_k"],
                "kv_v": snap["kv_v"],
            },
            "api": {
                "base_url": self.config.api_base_url,
                "network_url": settings.network_url(self.config),
                "key_hint": settings.key_hint(self.config.api_key),
                "model": MODEL_ID,
                "subagent_model": SUBAGENT_MODEL_ID,
                "slug": clients.MODEL_SLUG,
                "subagent_slug": clients.SUBAGENT_SLUG,
            },
            "settings_pending": pending_keys,
            "catalog": catalog,
            "presets": {
                k: {
                    "category": v.get("category", "standard"),
                    "title": v["title"],
                    "badge": v["badge"],
                    "label": v["label"],
                    "tier": v["tier"],
                    "context": v["context"],
                    "max_seqs": v["max_seqs"],
                    "note": v["note"],
                    "spec_type": v["spec_type"],
                    "kv_k": v["kv_k"],
                    "kv_v": v["kv_v"],
                    "download_gb": round(
                        provision.preset_download_bytes(k, self.config.vision, self.config.spec_enabled) / 1e9, 1
                    ),
                }
                for k, v in PRESETS.items()
            },
            **snap,
            "setup": setup_snap,
            "update": self.updater.snapshot(),
            "switching_to": switching_to,
            "phases": sup.phases() if snap["state"] in ("starting", "preflight") else [],
            "live": self.tracker.latest if ready else None,
            "totals": self.tracker.totals() if ready else None,
            "metrics_error": self.metrics_error if ready else None,
            "gpu": card if card and time.time() - card.get("t", 0) < 8 else (catalog_card if catalog_card else None),
            "gpus": list(self.gpu.all_gpus),
            "gpu_selection": {
                "auto": sel["auto"] if sel else not bool(self.config.gpu_match),
                "gpu_match": self.config.gpu_match,
                "backend": resolved_backend,
                "recommended_preset": sel["recommended_preset"] if sel else preset_key,
                "alternate_free_gpu": sel.get("alternate_free_gpu") if sel else None,
                "reason": sel["reason"] if sel else "",
            },
            "gpu_error": self.gpu.error,
            "samples": samples,
            "requests": [r for r in self.tracker.requests if r["seq"] > request_seq] if ready else [],
            "request_seq": self.tracker.request_seq,
            "log": sup.log.since(log_seq),
            "log_seq": sup.log.seq,
        }

    # ---- settings ----------------------------------------------------------------

    def _model_busy(self) -> bool:
        return self.supervisor.state in ("preflight", "starting", "ready", "stopping")

    def settings_json(self) -> dict:
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            pending = sorted(self.pending)
            after_restart = sorted(self.after_restart)
        key = saved.pop("api_key")
        preset_key = saved.get("preset") or self.supervisor.preset
        preset = PRESETS[preset_key]
        card = self.gpu.latest or (self.gpu.selection.get("card") if self.gpu.selection else None)
        resolved_backend = self.supervisor.backend or self.setup.backend or resolve_backend(self.config.backend, card)
        models_dir = Path(self.setup.location) if self.setup.location else self.config.resolved_models_dir()
        catalog = tailored_catalog(
            card,
            resolved_backend,
            models_dir=None if self.config.mock else models_dir,
            vision=self.config.vision,
            spec_enabled=self.config.spec_enabled,
        )
        preset_options = [
            {
                "id": m["id"],
                "title": m["title"],
                "short": m["short"],
                "category": m["category"],
                "group": m["group"],
                "badge": m["role_badge"],
                "quant_badge": m["quant_badge"],
                "tagline": m["tagline"],
                "drafter_label": m["drafter_label"],
                "context": m["context_target"],
                "kv": f"{m['kv_k']}/{m['kv_v']}",
                "vram_gib": m["vram_gib"],
                "has_dflash2": "dflash" in (m.get("spec_type") or "").lower(),
                "draft_tokens": int(PRESETS[m["id"]].get("draft_n_max") or 7),
                "model_gb": m["model_gb"],
                "missing_gb": m["missing_gb"],
                "installed": (m["id"] in self._mock_installed) if self.config.mock else m["installed"],
                "fits_gpu": m["fits_gpu"],
                "is_default": m["is_default"],
            }
            for m in catalog
        ]
        return {
            "values": saved,
            "preset_options": preset_options,
            "key_hint": settings.key_hint(key),
            "pending": pending,
            "after_restart": after_restart,
            "addresses": settings.local_addresses(),
            "primary": settings.primary_address(),
            "running": self._model_busy(),
            "platform": "windows" if os.name == "nt" else "linux",
            "model": MODEL_ID,
            "subagent_model": SUBAGENT_MODEL_ID,
            "preset": preset_key,
            "preset_context": preset["context"],
            "preset_kv": f"{preset['kv_k']}/{preset['kv_v']}",
            "preset_draft_tokens": int(preset.get("draft_n_max") or 7),
            "preset_has_dflash2": "dflash" in (preset.get("spec_type") or "").lower(),
            "gpu_free_mib": card.get("mem_free") if card else None,
            "gpu_total_mib": card.get("mem_total") if card else None,
            "gpu_name": (card.get("short_name") or card.get("name")) if card else "",
            "agents": [{"id": agent, "label": clients.AGENTS[agent]} for agent in clients.AGENT_IDS],
            "clients": self.supervisor.clients,
            "file": "" if self.config.mock else str(self.settings_file),
            "choices": {
                "context": list(CONTEXT_CHOICES),
                "kv_cache": list(KV_CACHE_CHOICES),
                "reasoning_effort": list(VALID_REASONING_EFFORTS),
                "draft_sampling": list(DRAFT_SAMPLING_MODES),
            },
            "limits": {
                "context_size": [0, NATIVE_MAX_CONTEXT],
                "draft_tokens": [0, settings.MAX_DRAFT_TOKENS],
                "slots": [1, settings.MAX_SLOTS],
                "ram_cache_gib": [0, settings.MAX_RAM_CACHE_GIB],
                "port": [settings.MIN_PORT, 65535],
            },
        }

    def save_settings(self, changes: dict) -> dict:
        """Validate, persist, and stage/apply settings changes."""
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            merged, error, field_name = settings.validate(self.config, saved, changes)
            if error:
                return {"ok": False, "error": error, "field": field_name}
            changed = {key: value for key, value in merged.items() if saved[key] != value}
            if changed and not self.config.mock:
                to_write = dict(changed)
                if "ram_cache_gib" in to_write:
                    to_write["cache_ram_mib"] = int(to_write["ram_cache_gib"]) * 1024
                if "api_host" in to_write:
                    to_write["lan"] = to_write["api_host"] == "0.0.0.0"
                try:
                    save_settings(to_write, self.settings_file)
                except (OSError, ValueError) as exc:
                    return {"ok": False, "error": f"The settings file could not be written: {exc}", "field": ""}
            busy = self._model_busy()
            if not busy:
                for key, value in self.pending.items():
                    self._apply_one(key, value)
                self.pending = {}
            for key, value in changed.items():
                if key in settings.RESTART_KEYS:
                    self.after_restart[key] = value
                elif key in settings.MODEL_KEYS and busy:
                    self.pending[key] = value
                else:
                    self._apply_one(key, value)
            live = settings.values(self.config)
            self.pending = {key: value for key, value in self.pending.items() if live[key] != value}
            self.after_restart = {key: value for key, value in self.after_restart.items() if live[key] != value}
            if changed:
                self.supervisor.log.add("--- Settings saved: " + ", ".join(sorted(changed)), "step")
            return {
                "ok": True,
                "changed": sorted(changed),
                "pending": sorted(self.pending),
                "after_restart": sorted(self.after_restart),
                "clients": self._agents_changed(changed),
            }

    def _apply_one(self, key: str, value) -> None:
        setattr(self.config, key, value)
        if key == "preset":
            self.config.preset_explicit = True
            self.supervisor.preset = value
        elif key == "ram_cache_gib":
            self.config.cache_ram_mib = int(value) * 1024
        elif key == "api_host":
            self.config.lan = value == "0.0.0.0"

    def _agents_changed(self, changed: dict) -> dict:
        if "agents" not in changed or self.config.mock or not self.config.register_clients:
            return self.supervisor.clients
        self.supervisor.refresh_clients(write=True)
        return self.supervisor.clients

    def apply_pending(self) -> None:
        """Apply model settings saved while llama-server was running right before the next start."""
        with self._settings_lock:
            for key, value in self.pending.items():
                self._apply_one(key, value)
            self.pending = {}

    def _on_setup_done(self) -> None:
        with self._switch_lock:
            force_start = self._switch_autostart
            self._switch_autostart = False
        if force_start:
            if not self.quit_event.is_set():
                self.supervisor.start(self.setup.preset or self.config.preset)
            return
        self._start_or_idle()

    def switch_model(self, preset_id: str) -> dict:
        """One-click download (if needed) and load of any Standard, Cybersecurity, or Uncensored model."""
        if preset_id not in PRESETS:
            return {"ok": False, "error": f"Unknown model preset: {preset_id}"}
        preset = PRESETS[preset_id]
        with self._switch_lock:
            if self.setup.state == "running" or self._switching_to:
                return {"ok": False, "error": "Another model switch or download is already in progress."}
            backend = self.setup.backend or self.supervisor.backend or resolve_backend(self.config.backend, self.gpu.latest)
            if self.config.mock:
                installed = preset_id in self._mock_installed
                self._mock_installed.add(preset_id)
            else:
                install = provision.check_installation(self.config, preset_id, backend=backend)
                installed = bool(install["ready"])
                if not installed:
                    disk_err = self.setup.disk_check_for_preset(preset_id, backend=backend)
                    if disk_err:
                        return {"ok": False, "error": disk_err}
            if not self.config.mock:
                try:
                    save_settings({"preset": preset_id}, self.settings_file)
                except (OSError, ValueError) as exc:
                    return {"ok": False, "error": f"The settings file could not be written: {exc}"}
            with self._settings_lock:
                self.config.preset = preset_id
                self.config.preset_explicit = True
                self.pending.pop("preset", None)
            self._switching_to = preset_id
            repo = ARTIFACTS[preset["target"]]["repo"]
            self.supervisor.log.add(f"--- Switching model to {preset['title']} ({repo})", "step")

        def _worker() -> None:
            try:
                if self._model_busy():
                    self.supervisor.stop()
                    self.quit_event.wait(1.5)
                if self.quit_event.is_set():
                    return
                self.apply_pending()
                self.supervisor.preset = preset_id
                self.setup.preset = preset_id
                if not self.config.mock:
                    cur_backend = self.setup.backend or self.supervisor.backend or resolve_backend(self.config.backend, self.gpu.latest)
                    ready_now = provision.check_installation(self.config, preset_id, backend=cur_backend)["ready"]
                    if not ready_now:
                        with self._switch_lock:
                            self._switch_autostart = True
                        target_dir = self.setup.location or str(self.config.resolved_models_dir())
                        err = self.setup.start(target_dir, preset_name=preset_id)
                        if err:
                            with self._switch_lock:
                                self._switch_autostart = False
                            self.supervisor.log.add(f"Model download could not start: {err}", "error")
                        return
                self.supervisor.start(preset_id)
            finally:
                with self._switch_lock:
                    if self._switching_to == preset_id:
                        self._switching_to = ""

        threading.Thread(target=_worker, name="model-switch", daemon=True).start()
        return {"ok": True, "action": "loading" if installed else "downloading", "preset": preset_id}

    def restart_model(self) -> None:
        self.supervisor.stop()
        # Give Windows WDDM / NVIDIA driver a short moment to reclaim VRAM before measuring free VRAM again
        self.quit_event.wait(2.5)
        if not self.quit_event.is_set():
            self.apply_pending()
            preset = self.config.preset
            self.supervisor.preset = preset
            if not self.config.mock:
                backend = self.setup.backend or resolve_backend(self.config.backend, self.gpu.latest)
                install = provision.check_installation(self.config, preset, backend=backend)
                if not install["ready"]:
                    with self._switch_lock:
                        self._switch_autostart = True
                    target_dir = self.setup.location or str(self.config.resolved_models_dir())
                    err = self.setup.start(target_dir, preset_name=preset)
                    if err:
                        with self._switch_lock:
                            self._switch_autostart = False
                        self.setup.check(preset)
                    return
            self.supervisor.start(preset)

    # ---- window lifecycle --------------------------------------------------------

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.config.station_port}/"

    def open_window(self) -> None:
        self.window_opened_at = time.time()
        self.browser, self.browser_tracked = launch_window(self.url)
        if self.browser is not None:
            threading.Thread(target=self._classify_browser, daemon=True).start()

    def _classify_browser(self) -> None:
        assert self.browser is not None
        try:
            self.browser.wait(timeout=8)
            self.browser_tracked = False
        except subprocess.TimeoutExpired:
            self.browser_tracked = True

    def note_poll(self) -> None:
        self.last_poll = time.time()

    def window_gone(self) -> bool:
        if not self.window_opened_at:
            return False
        now = time.time()
        browser_alive = self.browser is not None and self.browser.poll() is None
        if not self.last_poll:
            return now - self.window_opened_at > 120 and not browser_alive
        idle = now - self.last_poll
        if idle <= 6:
            return False
        if self.bye_at >= self.last_poll:
            return True
        if self.browser_tracked:
            return not browser_alive
        if self.browser_tracked is None:
            return False
        return idle > 150

    # ---- lifecycle ---------------------------------------------------------------

    def make_server(self) -> ThreadingHTTPServer:
        handler = type("Handler", (_Handler,), {"station": self})
        httpd = ThreadingHTTPServer(("127.0.0.1", self.config.station_port), handler)
        httpd.daemon_threads = True
        return httpd

    def serve(self) -> None:
        self.httpd = self.make_server()
        threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True).start()

    def apply_update(self) -> dict:
        if self.setup.state == "running":
            return {"ok": False, "error": "Finish or cancel the active model download first."}
        return self.updater.start_install(self._handoff_update)

    def _handoff_update(self, staged_path: Path) -> None:
        if self.config.mock:
            return
        relaunch_args: list[str] = []
        if not self.config.open_window:
            relaunch_args.append("--no-window")
        rel = self.updater.release or {}
        is_mig = bool(rel.get("is_migration", True))
        portable_target = Path(sys.executable).resolve() if (os.name == "nt" and installer.is_portable()) else None
        migrate_cfg = self.settings_file if self.settings_file.is_file() else None
        updater.spawn_handoff(
            staged_path,
            os.getpid(),
            relaunch_args=relaunch_args,
            portable_target=portable_target,
            is_migration=is_mig,
            migrate_config=migrate_cfg,
            old_parent_pid=updater.parent_bootloader_pid(),
        )
        # Brief pause so the dashboard sees status="restarting" before the HTTP server shuts down.
        self.quit_event.wait(1.2)
        self.quit_event.set()

    def shutdown(self) -> None:
        self.quit_event.set()
        try:
            self.updater.cancel()
            self.setup.cancel()
            self.supervisor.shutdown()
        finally:
            self.gpu.stop()
            if self.httpd is not None:
                self.httpd.shutdown()
                self.httpd.server_close()

    def _boot(self) -> None:
        try:
            # 0. Update installed Windows executable/shortcuts immediately when launching a newer release exe
            if not self.config.mock:
                updater.cleanup_old_updates()
                self.setup.install_app_only()

            # 1. Discover ALL GPUs at startup and pick the relevant one
            sel = self.gpu.discover_now(timeout=8.0)
            self.apply_gpu_selection(sel, recheck=False)

            if not self.config.mock and self.supervisor.check_external():
                self.setup.install_app_only()
                self.setup.state = "done"
                return
            state = self.setup.check(gpu_selection=sel)
            # Sync supervisor with auto-selected preset and resolved backend from hardware check
            self.supervisor.preset = self.setup.preset
            self.supervisor.context = self.config.effective_target_context(self.setup.preset)
            self.supervisor.kv_k, self.supervisor.kv_v = self.config.effective_kv(self.setup.preset)
            self.supervisor.backend = self.setup.backend
            if state in ("off", "done"):
                self._start_or_idle()
            elif state == "needed" and self.auto_setup:
                error = self.setup.start(self.setup_location, preset_name=self.setup.preset)
                if error:
                    self.supervisor.log.add(f"ERROR: Auto-setup could not start: {error}", "error")
            elif not self.config.mock:
                self.supervisor.refresh_clients(write=False)
        except Exception:
            LOG.exception("boot failed")
            self.supervisor.log.add("Installation check failed. See station.log for details.", "error")
            self.setup.state = "needed"

    def _start_or_idle(self) -> None:
        if self.quit_event.is_set():
            return
        if self.config.autostart:
            self.supervisor.start(self.setup.preset or self.config.preset)
        elif not self.config.mock:
            self.supervisor.refresh_clients(write=False)

    def run(self) -> int:
        self.serve()
        self.start_background()
        if not self.config.mock:
            self.setup.state = "checking"
        if self.config.open_window:
            self.open_window()
        threading.Thread(target=self._boot, name="boot", daemon=True).start()
        if sys.stdout is not None:
            print(f"Inkling Station {__version__}: dashboard {self.url}, API {self.config.api_base_url} (model: {MODEL_ID})", flush=True)
        try:
            while not self.quit_event.wait(1.0):
                if (
                    self.config.close_action == "stop"
                    and self.updater.status not in ("downloading", "verifying", "restarting")
                    and self.window_gone()
                ):
                    LOG.info("window closed, shutting down")
                    break
        except KeyboardInterrupt:
            pass
        self.shutdown()
        return 0


def _app_browsers() -> list[Path]:
    if os.name == "nt":
        roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")]
        relative = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")
        return [Path(root) / tail for tail in relative for root in roots if root]
    names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser")
    found = [shutil.which(name) for name in names]
    return [Path(p) for p in found if p]


def can_show_window() -> bool:
    if os.name == "nt":
        return True
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if any(path.is_file() for path in _app_browsers()) or any(shutil.which(name) for name in OTHER_BROWSERS):
        return True
    tool = shutil.which("xdg-mime")
    if not tool:
        return False
    try:
        handler = subprocess.run(
            [tool, "query", "default", "x-scheme-handler/http"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(handler.strip())


def launch_window(url: str) -> tuple[subprocess.Popen | None, bool | None]:
    """Open the dashboard in a standalone Edge/Chrome/Chromium --app window, or fall back to default browser."""
    for executable in _app_browsers():
        if not executable.is_file():
            continue
        profile = data_dir() / "window-profile"
        arguments = [
            str(executable),
            f"--app={url}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-gpu-compositing",
            "--disable-extensions",
            "--window-size=1340,920",
        ]
        try:
            return subprocess.Popen(
                arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ), None
        except OSError:
            LOG.exception("could not start %s", executable)
    webbrowser.open(url)
    return None, False


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"inkling-station/{__version__}"
    station: Station

    def log_message(self, format: str, *args) -> None:
        pass

    def _host_ok(self) -> bool:
        port = self.station.config.station_port
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def do_GET(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            page = resource_path("dashboard.html").read_text(encoding="utf-8").replace("__STATION_TOKEN__", self.station.token)
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/ping":
            self._json(200, {"app": "inkling-station", "version": __version__})
        elif url.path == "/api/settings":
            if self.headers.get("X-Station-Token") != self.station.token:
                self._send(403, b"Forbidden", "text/plain")
                return
            self._json(200, self.station.settings_json())
        elif url.path == "/api/state":
            if self.headers.get("X-Station-Token") == self.station.token:
                self.station.note_poll()

            def number(name: str) -> float:
                try:
                    return float(query.get(name, ["0"])[0])
                except ValueError:
                    return 0.0

            self._json(200, self.station.state_json(number("since"), int(number("log")), int(number("req"))))
        elif url.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        station = self.station
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._send(400, b"Bad request", "text/plain")
            return
        raw = self.rfile.read(length) if length else b""
        if url.path == "/api/bye":
            if parse_qs(url.query).get("token", [""])[0] == station.token:
                station.bye_at = time.time()
            self._send(204, b"")
            return
        if self.headers.get("X-Station-Token") != station.token:
            self._send(403, b"Forbidden", "text/plain")
            return
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            self._json(400, {"error": "Body must be a JSON object"})
            return

        sup = station.supervisor
        if url.path == "/api/gpu/select":
            if sup.state in ("preflight", "starting", "ready", "stopping") or station.setup.state == "running":
                self._json(409, {"error": "Stop the model (or finish setup) before switching GPUs"})
                return
            result = station.select_gpu(str(payload.get("gpu_match") or ""))
            self._json(200, result)
        elif url.path == "/api/setup/start":
            preset = payload.get("preset") or sup.preset
            error = station.setup.start(str(payload.get("location") or ""), preset_name=preset)
            self._json(200, {"ok": not error, "error": error})
        elif url.path == "/api/setup/check":
            preset = payload.get("preset") or sup.preset
            reprobe = bool(payload.get("reprobe"))
            if "location" in payload and str(payload.get("location") or "").strip():
                loc = str(payload["location"]).strip()
                station.setup.location = loc
                station.config.models_dir = loc
            if preset in PRESETS:
                sup.preset = preset
                sup.context = PRESETS[preset]["context"]
                sup.kv_k = PRESETS[preset]["kv_k"]
                sup.kv_v = PRESETS[preset]["kv_v"]
                station.config.preset = preset
                station.config.preset_explicit = True
            if station.setup.state in ("needed", "failed", "done", "off"):
                if not reprobe and station.gpu.selection is not None:
                    # Fast synchronous re-check (~2 ms) so clicking model cards before download feels instant
                    station.setup.check(preset, gpu_selection=station.gpu.selection)
                else:
                    station.setup.state = "checking"
                    threading.Thread(target=station.setup.check, args=(preset,), name="setup-check", daemon=True).start()
            self._json(200, {"ok": True, "preset": station.setup.preset, "setup_state": station.setup.state})
        elif url.path == "/api/setup/cancel":
            threading.Thread(target=station.setup.cancel, name="setup-cancel", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/start":
            preset = payload.get("preset") or sup.preset
            if preset not in PRESETS:
                self._json(400, {"error": "Unknown preset"})
                return
            if not station.config.mock:
                backend = station.setup.backend or resolve_backend(station.config.backend, station.gpu.latest)
                install = provision.check_installation(station.config, preset, backend=backend)
                if not install["ready"]:
                    station.setup.check(preset)
                    self._json(409, {"error": f"Finish setup for preset '{preset}' first"})
                    return
            save_settings({"preset": preset})
            self._json(200, {"ok": sup.start(preset, force=bool(payload.get("force")))})
        elif url.path == "/api/settings":
            values = payload.get("values")
            if not isinstance(values, dict):
                self._json(400, {"ok": False, "error": "values must be a JSON object", "field": ""})
                return
            self._json(200, station.save_settings(values))
        elif url.path == "/api/restart":
            threading.Thread(target=station.restart_model, name="restart", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/model/switch":
            preset_id = str(payload.get("preset") or "").strip()
            self._json(200, station.switch_model(preset_id))
        elif url.path == "/api/stop":
            threading.Thread(target=sup.stop, name="stop", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/update/check":
            started = station.updater.check_async(manual=True)
            self._json(200, {"ok": True, "started": started, "update": station.updater.snapshot()})
        elif url.path == "/api/update/install":
            self._json(200, station.apply_update())
        elif url.path == "/api/update/cancel":
            station.updater.cancel()
            self._json(200, {"ok": True})
        elif url.path == "/api/update/dismiss":
            station.updater.dismiss()
            self._json(200, {"ok": True})
        elif url.path == "/api/quit":
            self._json(200, {"ok": True})
            station.quit_event.set()
        else:
            self._send(404, b"Not found", "text/plain")


# ---- entry point -------------------------------------------------------------------


def _message_box(text: str, title: str = "Inkling Station", icon: int = 0x10) -> None:
    if os.name != "nt" or (sys.stdout is not None and sys.stdout.isatty()):
        print(text, file=sys.stdout if icon == 0x40 and sys.stdout is not None else sys.stderr)
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, icon)
    except Exception:
        LOG.error(text)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _running_instance_version(port: int) -> str | None:
    try:
        status, body = http_get(f"http://127.0.0.1:{port}/api/ping", timeout=1.5)
        data = json.loads(body)
        if status == 200 and data.get("app") == "inkling-station":
            return str(data.get("version") or "unknown")
    except (OSError, urllib.error.URLError, ValueError):
        pass
    return None


def _running_instance(port: int) -> bool:
    return _running_instance_version(port) is not None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="Inkling-Station",
        description="Inkling 2 Mini on llama.cpp (NVIDIA RTX 5090 CUDA 13.5 & AMD RX 6800 XT Vulkan/ROCm).",
    )
    p.add_argument("--config", help="Path to inkling-station.json")
    p.add_argument("--preset", choices=sorted(PRESETS), help="Model & drafter preset")
    p.add_argument("--backend", choices=VALID_BACKENDS, help="GPU backend: auto (default), cuda, vulkan or rocm")
    p.add_argument("--api-host", dest="api_host", help="IPv4 address to bind API (default: 127.0.0.1)")
    p.add_argument("--api-key", dest="api_key", help="Bearer API key required by clients")
    p.add_argument("--api-port", "--port", type=int, dest="api_port", help="Port of the OpenAI API (default: 8001)")
    p.add_argument("--station-port", type=int, help="Port of the dashboard (default: 8011)")
    p.add_argument("--context", type=int, dest="context_size", help="Context window (0=preset default, up to 1048576)")
    p.add_argument("--kv-cache", choices=KV_CACHE_CHOICES, dest="kv_cache", help="KV cache format (default: auto)")
    p.add_argument("--slots", type=int, dest="slots", help="Concurrent request slots sharing unified KV (1..4)")
    p.add_argument("--main-first", action="store_true", dest="main_first", default=None,
                   help="Expose inkling-2-mini-subagent with subagent context budget when slots >= 2")
    p.add_argument("--ram-cache-gib", type=int, dest="ram_cache_gib", help="Host-RAM prefix cache in GiB (0..128)")
    p.add_argument("--draft-tokens", type=int, dest="draft_tokens", help="Speculative draft tokens per round (0=default, 1..15)")
    p.add_argument("--draft-sampling", choices=DRAFT_SAMPLING_MODES, dest="draft_sampling",
                   help="Speculative draft sampling: probabilistic (default, faster reasoning) or greedy")
    p.add_argument("--effort", dest="reasoning_effort", help="Default reasoning_effort (none..max)")
    p.add_argument("--vision", action="store_true", default=None, help="Load mmproj-F16.gguf (~640 MiB VRAM)")
    p.add_argument("--no-spec", action="store_false", dest="spec_enabled", default=None, help="Disable speculative decoding")
    p.add_argument("--lan", action="store_true", default=None, help="Bind API to 0.0.0.0 (LAN)")
    p.add_argument("--no-autostart", action="store_false", dest="autostart", default=None)
    p.add_argument("--no-window", "--no-browser", action="store_false", dest="open_window", default=None)
    p.add_argument("--no-register-clients", action="store_false", dest="register_clients", default=None)
    p.add_argument("--no-fit-context", action="store_false", dest="fit_context", default=None)
    p.add_argument("--keep", action="store_const", const="keep", dest="close_action", default=None,
                   help="Keep the model running when the window closes")
    p.add_argument("--gpu", dest="gpu_match", help="Substring of target GPU name (e.g. 5090, 6800, 3080)")
    p.add_argument("--models-dir", "--location", dest="models_dir", help="Folder holding GGUF checkpoints")
    p.add_argument("--llama-bin", dest="llama_server_bin", help="Path to llama-server(.exe)")
    p.add_argument("--extra-args", help="Extra arguments appended to llama-server")
    p.add_argument("--extra-env", dest="extra_env", help="Extra KEY=VALUE environment pairs for llama-server")
    p.add_argument("--mock", action="store_true", default=None, help="Fake server instead of GPU")
    p.add_argument("--setup", action="store_true", help="Download llama.cpp b12905 + preset GGUFs and exit")
    p.add_argument("--check", action="store_true", help="Print installation, relevant GPU & VRAM fit state as JSON")
    p.add_argument("--dry-run", action="store_true", help="Print resulting llama-server command and exit")
    p.add_argument("--list-presets", action="store_true", help="List all presets with 16 GB & 32 GB VRAM budgets")
    p.add_argument("--uninstall", action="store_true",
                   help="Remove the installed app and shortcuts (engine binaries and models are kept)")
    p.add_argument("--version", action="store_true")
    return p


def _detect_selection_and_defaults(config: Config) -> tuple[dict, str, str]:
    rows = query_once(config.gpu_match, include_all=True)
    sel = select_relevant_gpu(rows, match=config.gpu_match, requested_backend=config.backend, vision=config.vision)
    backend = sel["backend"]
    preset = config.preset if config.preset_explicit else sel["recommended_preset"]
    return sel, backend, preset


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        _message_box(f"Inkling Station {__version__} (llama.cpp {LLAMA_CPP_TAG})", icon=0x40)
        return 0
    logging.basicConfig(
        filename=str(data_dir() / "station.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        overrides = {
            k: getattr(args, k)
            for k in (
                "preset", "backend", "api_host", "api_key", "api_port", "station_port",
                "context_size", "kv_cache", "slots", "main_first", "ram_cache_gib",
                "draft_tokens", "draft_sampling", "reasoning_effort", "vision",
                "spec_enabled", "lan", "autostart", "open_window", "close_action", "gpu_match",
                "models_dir", "llama_server_bin", "extra_args", "extra_env",
                "register_clients", "fit_context", "mock",
            )
            if getattr(args, k, None) is not None
        }
        config = load_config(args.config, overrides)

        if args.uninstall:
            _message_box(uninstall_message(config), icon=0x40)
            installer.uninstall_app()
            return 0

        if args.list_presets:
            sel, backend, _ = _detect_selection_and_defaults(config)
            card = sel["card"]
            catalog = tailored_catalog(
                card,
                backend,
                models_dir=config.resolved_models_dir(),
                vision=config.vision,
                spec_enabled=config.spec_enabled,
            )
            print(f"Inkling Station {__version__} · llama.cpp {LLAMA_CPP_TAG}")
            print(f"GPU: {sel['reason']}\n")
            for item in catalog:
                tag = {
                    "recommended": "DEFAULT ",
                    "tailored": "TAILORED",
                    "compact": "COMPACT ",
                    "too_large": "OVER-VRM",
                }[item["group"]]
                ctx_s = f"{item['context_fit_gpu'] // 1024}K" if item["context_fit_gpu"] else "-"
                inst = " [installed]" if item["installed"] else ""
                print(
                    f"[{tag}] {item['id']:19s} | {item['model_gb']:5.2f} GB | GPU ctx: {ctx_s:4s} | "
                    f"{item['drafter_label']}{inst}"
                )
                print(f"           {item['title']} ({item['role_badge']}) -- {item['note']}")
            return 0

        if args.setup:
            sel, backend, preset = _detect_selection_and_defaults(config)
            print(f"=== {sel['reason']}", flush=True)
            result = provision.provision_preset(config, preset, backend=backend, progress=lambda m: print(m, flush=True))
            if installer.install_needed():
                try:
                    print(f"=== App installed: {installer.install_app()}", flush=True)
                except Exception as exc:
                    print(f"WARNING: Could not install shortcuts ({exc})", flush=True)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ready"] else 1

        if args.check:
            sel, backend, preset = _detect_selection_and_defaults(config)
            card = sel["card"]
            install = provision.check_installation(config, preset, backend=backend)
            catalog = tailored_catalog(
                card,
                backend,
                models_dir=config.resolved_models_dir(),
                vision=config.vision,
                spec_enabled=config.spec_enabled,
            )
            fit_cur = fit_context(card["mem_free"], preset, vision=config.vision) if card and card.get("mem_free") is not None else None
            fit_16g = fit_context(15200, preset, vision=config.vision)
            fit_32g = fit_context(30200, preset, vision=config.vision)
            print(json.dumps({
                "version": __version__,
                "llama_cpp_tag": LLAMA_CPP_TAG,
                "packaged": installer.is_packaged(),
                "preset": preset,
                "backend_resolved": backend,
                "gpu_selection": {
                    "auto": sel["auto"],
                    "reason": sel["reason"],
                    "recommended_preset": sel["recommended_preset"],
                },
                "gpu_selected": card,
                "gpus": sel["all_gpus"],
                "models_for_gpu": [
                    {
                        "id": m["id"],
                        "title": m["title"],
                        "group": m["group"],
                        "is_default": m["is_default"],
                        "model_gb": m["model_gb"],
                        "context_fit_gpu": m["context_fit_gpu"],
                        "installed": m["installed"],
                    }
                    for m in catalog
                    if m["group"] in ("recommended", "tailored")
                ],
                "install": install,
                "fit_current_gpu": fit_cur,
                "fit_16gb_ref": fit_16g,
                "fit_32gb_ref": fit_32g,
            }, indent=2, ensure_ascii=False))
            return 0

        if args.dry_run:
            sel, backend, preset = _detect_selection_and_defaults(config)
            card = sel["card"]
            ref_mib = card["mem_free"] if (card and card.get("mem_free")) else (30200 if "32g" in preset else 15200)
            target_ctx = config.effective_target_context(preset)
            def_k, def_v = config.effective_kv(preset)
            kv_override = None if config.kv_cache == "auto" else (def_k, def_v)
            fit = fit_context(
                ref_mib, preset, max_context=target_ctx, vision=config.vision,
                kv_override=kv_override, slots=config.slots, spec_enabled=config.spec_enabled,
            )
            ctx = fit["context"] if (config.fit_context and fit) else target_ctx
            kv_k = fit["kv_k"] if (config.fit_context and fit) else def_k
            kv_v = fit["kv_v"] if (config.fit_context and fit) else def_v
            server = provision.find_llama_server(config, backend=backend) or (
                provision.backend_bin_dir(config, backend) / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
            )
            gpu_idx = card["index"] if (card and card.get("vendor") == "nvidia") else None
            device_id = resolve_ggml_device(server, card, backend)
            cmd, env = build_command(
                config, server, preset, ctx, kv_k, kv_v, backend=backend, gpu_index=gpu_idx, device_id=device_id
            )
            print(f"# {sel['reason']}")
            if backend == "cuda" and "CUDA_VISIBLE_DEVICES" in env:
                print(f"# CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}  (GPU: {card['name']})")
            print(" ".join(cmd))
            return 0

        if config.mock and args.api_port is None:
            config.api_port = _free_port()

        if config.open_window and not can_show_window():
            config.open_window = False

        running_ver = _running_instance_version(config.station_port)
        if running_ver is not None:
            if running_ver != __version__:
                _message_box(
                    f"Inkling Station {running_ver} is already running on port {config.station_port}.\n\n"
                    f"Click Quit in the running window first, then launch Inkling Station {__version__}.",
                    icon=0x30,
                )
                return 0
            if config.open_window:
                launch_window(f"http://127.0.0.1:{config.station_port}/")
            return 0

        # Linux AppImage self-install and handover into ~/.local/share/inkling-station/app
        if installer.image_dir() is not None and not config.mock:
            arguments = list(sys.argv[1:] if argv is None else argv)
            if not arguments and not can_show_window():
                arguments = ["--setup"]
            problem = installer.linux_handover(arguments)
            if problem:
                LOG.warning("app not installed: %s", problem)
                print(f"The app could not be installed ({problem}). Running from the image this time.", file=sys.stderr)

        station = Station(config)
        station.auto_setup = bool(args.setup)
        station.setup_location = config.models_dir or ""

        def stop(signum, frame) -> None:
            station.quit_event.set()

        for sig_name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, sig_name):
                try:
                    signal.signal(getattr(signal, sig_name), stop)
                except (ValueError, OSError):
                    pass

        return station.run()
    except OSError as exc:
        LOG.exception("startup failed")
        _message_box(f"Inkling Station could not start:\n{exc}\n\nIs the dashboard port already in use?")
        return 1
    except (ValueError, json.JSONDecodeError) as exc:
        LOG.exception("configuration error")
        _message_box(f"Error in the configuration:\n{exc}")
        return 2
    except Exception as exc:
        LOG.exception("fatal")
        _message_box(f"Inkling Station crashed:\n{exc!r}\n\nDetails: {data_dir() / 'station.log'}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
