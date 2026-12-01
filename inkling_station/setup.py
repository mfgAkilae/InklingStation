"""First-run Setup-State-Machine fuer Inkling Station (analog zu Qwen Station, aber ohne WSL).

Laedt das gepinnte llama.cpp-Vulkan-Release (b12905) sowie Target- und Drafter-GGUFs des gewaehlten
Presets mit Byte-genauem Live-Fortschritt und Cancel-/Resume-Unterstuetzung.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from . import gpu, provision
from .config import ARTIFACTS, LLAMA_CPP_TAG, PRESETS, Config, save_settings

MIN_FREE_GB = 18  # ~12 GB Target + ~0.5 GB Drafter + ~0.2 GB llama.cpp + Puffer

STEPS = (
    ("engine", f"llama.cpp {LLAMA_CPP_TAG} (Vulkan)", 8),
    ("target", "Inkling 2 Mini Target (Mainline GGUF)", 75),
    ("drafter", "Speculative Drafter (DFlash2 / DSpark)", 12),
    ("verify", "Verify sizes & provenance", 5),
)


def suggest_location(config: Config) -> str:
    return str(config.resolved_models_dir())


class Setup:
    def __init__(self, config: Config, log) -> None:
        self.config = config
        self.log = log
        self.state = "off"  # off | checking | needed | running | done | failed
        self.preset = config.preset
        self.checks: list[dict] = []
        self.steps: list[dict] = []
        self.location = suggest_location(config)
        self.error: str | None = None
        self.started_at = 0.0
        self.fresh = False
        self.on_done: Callable[[], None] | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._step_started: dict[str, float] = {}

    def _reset_steps(self) -> None:
        self.steps = [
            {"id": sid, "label": label, "weight": weight, "status": "pending", "seconds": 0.0, "progress": None}
            for sid, label, weight in STEPS
        ]
        self._step_started = {}

    def _set_step(self, sid: str, status: str, progress: list[int] | None = None) -> None:
        now = time.time()
        with self._lock:
            for step in self.steps:
                if step["id"] == sid:
                    if status == "active" and sid not in self._step_started:
                        self._step_started[sid] = now
                    if sid in self._step_started:
                        step["seconds"] = round(now - self._step_started[sid], 1)
                    step["status"] = status
                    if progress is not None:
                        step["progress"] = progress
                    break

    def check(self, preset_name: str | None = None) -> str:
        if self.config.mock:
            self.state = "off"
            return self.state
        preset_name = preset_name or self.config.preset
        self.preset = preset_name
        install = provision.check_installation(self.config, preset_name)
        checks: list[dict] = []

        # 1. GPU-Check
        try:
            rows = gpu.query_once(self.config.gpu_match, timeout=6.0)
            card = gpu.pick(rows, self.config.gpu_match)
        except Exception:
            card = None
        if card and card.get("mem_total"):
            gib = card["mem_total"] / 1024.0
            enough = gib >= 14.5
            checks.append({
                "label": "GPU",
                "ok": enough,
                "warn": not enough,
                "blocking": False,
                "detail": f"{card['name']} ({gib:.1f} GiB VRAM)" + ("" if enough else " — tight for 16 GB presets"),
            })
        else:
            checks.append({
                "label": "GPU",
                "ok": True,
                "warn": True,
                "blocking": False,
                "detail": "Could not read GPU VRAM yet (Vulkan runtime still works)",
            })

        # 2. Disk-Space-Check
        models_dir = Path(self.location or suggest_location(self.config))
        probe = models_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        needed_gb = round(provision.preset_download_bytes(preset_name, self.config.vision, self.config.spec_enabled) / 1e9 + 1.5, 1)
        try:
            free_gb = shutil.disk_usage(probe).free / (1024 ** 3)
            disk_ok = free_gb >= needed_gb
            checks.append({
                "label": "Disk space",
                "ok": disk_ok,
                "warn": False,
                "blocking": not disk_ok,
                "detail": f"{free_gb:.1f} GiB free at {probe} (needs ~{needed_gb:.1f} GB for {preset_name})",
            })
        except OSError:
            checks.append({
                "label": "Disk space",
                "ok": True,
                "warn": True,
                "blocking": False,
                "detail": f"Folder will be created: {models_dir}",
            })

        # 3. Runtime-Check
        checks.append({
            "label": f"llama.cpp {LLAMA_CPP_TAG}",
            "ok": install["llama_server_ok"],
            "warn": False,
            "blocking": False,
            "detail": install["llama_server"] if install["llama_server_ok"] else "Will be downloaded (~140 MB, native Vulkan — no WSL)",
        })

        # 4. Model-Check
        missing = install["missing_models"]
        checks.append({
            "label": f"Models ({preset_name})",
            "ok": not missing,
            "warn": False,
            "blocking": False,
            "detail": "All files present and size-verified" if not missing else
                      "Missing: " + ", ".join(ARTIFACTS[k]["local"] for k in missing),
        })

        with self._lock:
            self.checks = checks
            self.state = "done" if install["ready"] else "needed"
        return self.state

    def start(self, location: str = "", preset_name: str | None = None) -> str:
        with self._lock:
            if self.state == "running":
                return "Setup is already running."
            preset_name = preset_name or self.preset or self.config.preset
            if preset_name not in PRESETS:
                return f"Unknown preset: {preset_name}"
            target_dir = (location or self.location or suggest_location(self.config)).strip()
            if not target_dir:
                return "Choose a folder for the models."
            self.location = target_dir
            self.preset = preset_name
            self.config.preset = preset_name
            self.config.models_dir = target_dir
            save_settings({"models_dir": target_dir, "preset": preset_name})
            self._cancel.clear()
            self._reset_steps()
            self.error = None
            self.started_at = time.time()
            self.state = "running"

        threading.Thread(target=self._run, name="setup-worker", daemon=True).start()
        return ""

    def cancel(self) -> None:
        self._cancel.set()

    def _run(self) -> None:
        preset_name = self.preset
        preset = PRESETS[preset_name]

        def log_progress(msg: str) -> None:
            self.log.add(msg, progress=msg.startswith("Downloading "))

        try:
            # 1. Engine (llama.cpp b12905 Vulkan)
            if provision.find_llama_server(self.config) is not None:
                self._set_step("engine", "skipped")
            else:
                self._set_step("engine", "active")
                provision.install_llama_cpp(
                    self.config,
                    progress=log_progress,
                    on_bytes=lambda done, total: self._set_step("engine", "active", [done, total]),
                    cancel_event=self._cancel,
                )
                self._set_step("engine", "done")

            # 2. Target GGUF (Mainline_Support)
            target_key = preset["target"]
            target_art = ARTIFACTS[target_key]
            target_local = self.config.resolved_models_dir() / target_art["local"]
            if target_local.is_file() and target_local.stat().st_size == target_art["bytes"]:
                self._set_step("target", "skipped", [target_art["bytes"], target_art["bytes"]])
            else:
                self._set_step("target", "active", [0, target_art["bytes"]])
                provision.download_artifact(
                    self.config,
                    target_key,
                    progress=log_progress,
                    on_bytes=lambda done, total: self._set_step("target", "active", [done, total]),
                    cancel_event=self._cancel,
                )
                self._set_step("target", "done", [target_art["bytes"], target_art["bytes"]])

            # 3. Drafter (+ optional Vision mmproj)
            drafter_key = preset.get("drafter") if self.config.spec_enabled else None
            if not drafter_key and not self.config.vision:
                self._set_step("drafter", "skipped")
            else:
                extra_keys = ([drafter_key] if drafter_key else []) + (["mmproj_f16"] if self.config.vision else [])
                total_extra = sum(ARTIFACTS[k]["bytes"] for k in extra_keys)
                all_present = all(
                    (self.config.resolved_models_dir() / ARTIFACTS[k]["local"]).is_file()
                    and (self.config.resolved_models_dir() / ARTIFACTS[k]["local"]).stat().st_size == ARTIFACTS[k]["bytes"]
                    for k in extra_keys
                )
                if all_present:
                    self._set_step("drafter", "skipped", [total_extra, total_extra])
                else:
                    completed_before = 0
                    self._set_step("drafter", "active", [0, total_extra])
                    for key in extra_keys:
                        art = ARTIFACTS[key]
                        base = completed_before
                        provision.download_artifact(
                            self.config,
                            key,
                            progress=log_progress,
                            on_bytes=lambda done, _t, b=base: self._set_step("drafter", "active", [b + done, total_extra]),
                            cancel_event=self._cancel,
                        )
                        completed_before += art["bytes"]
                    self._set_step("drafter", "done", [total_extra, total_extra])

            # 4. Final verification
            self._set_step("verify", "active")
            result = provision.check_installation(self.config, preset_name)
            if not result["ready"]:
                raise RuntimeError("Verification failed: missing files after download.")
            self._set_step("verify", "done")
            with self._lock:
                self.fresh = True
                self.state = "done"
            self.log.add("=== Setup complete. Starting Inkling 2 Mini ...", "step")
            if self.on_done:
                self.on_done()
        except provision.DownloadCancelled:
            with self._lock:
                for step in self.steps:
                    if step["status"] == "active":
                        step["status"] = "failed"
                self.state = "failed"
                self.error = "Setup cancelled. Completed downloads and partial files are kept."
            self.log.add("Setup cancelled by user.", "warn")
        except Exception as exc:
            with self._lock:
                for step in self.steps:
                    if step["status"] == "active":
                        step["status"] = "failed"
                self.state = "failed"
                self.error = str(exc)
            self.log.add(f"ERROR: Setup failed: {exc}", "error")

    def snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            steps_out = []
            for step in self.steps:
                item = dict(step)
                if item["status"] == "active" and item["id"] in self._step_started:
                    item["seconds"] = round(now - self._step_started[item["id"]], 1)
                steps_out.append(item)
            dl_gb = round(provision.preset_download_bytes(self.preset, self.config.vision, self.config.spec_enabled) / 1e9, 1)
            return {
                "state": self.state,
                "preset": self.preset,
                "location": self.location,
                "download_gb": dl_gb,
                "min_free_gb": max(MIN_FREE_GB, int(dl_gb) + 3),
                "checks": list(self.checks),
                "steps": steps_out,
                "error": self.error,
                "started_at": self.started_at,
                "fresh": self.fresh,
            }
