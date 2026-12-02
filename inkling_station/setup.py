"""First-run setup state machine for Inkling Station (native CUDA 13.5 or Vulkan, no WSL required).

Discovers all GPUs at startup, selects the relevant GPU, downloads the pinned llama.cpp release (b12905)
matching that GPU's backend plus the Mainline_Support target and speculative drafter GGUFs with live byte
progress and resume support, and installs the Windows executable (if running from Downloads) automatically.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from . import gpu, installer, provision
from .config import (
    ARTIFACTS,
    LLAMA_CPP_TAG,
    PRESETS,
    Config,
    fit_context,
    save_settings,
    suggest_models_dir,
)

MIN_FREE_GB = 18


def suggest_location(config: Config) -> str:
    return suggest_models_dir(config)


def uninstall_message(config: Config) -> str:
    folder = config.models_dir or suggest_location(config)
    if os.name != "nt":
        return (
            "Inkling Station is removed: the launcher, the menu entry and the app files. "
            f"The engine and models are kept.\nTo delete them too: rm -rf {folder}"
        )
    return (
        "Inkling Station is removed when you close this message. The engine and models are kept.\n\n"
        f"To delete them too, delete the folder: {folder}"
    )


def _backend_label(backend: str) -> str:
    cuda_label = (
        f"llama.cpp {LLAMA_CPP_TAG} (CUDA 13.5 + NVFP4 KV)"
        if os.name == "nt"
        else f"llama.cpp {LLAMA_CPP_TAG} (CUDA 13.5 + cudart)"
    )
    return {
        "cuda": cuda_label,
        "vulkan": f"llama.cpp {LLAMA_CPP_TAG} (Vulkan)",
        "rocm": f"llama.cpp {LLAMA_CPP_TAG} (ROCm gfx1030)",
    }.get(backend, f"llama.cpp {LLAMA_CPP_TAG} ({backend})")


class Setup:
    def __init__(self, config: Config, log) -> None:
        self.config = config
        self.log = log
        self.state = "off"  # off | checking | needed | running | done | failed
        self.preset = config.preset
        self.backend = "vulkan" if config.backend == "auto" else config.backend
        self.detected_gpu: dict | None = None
        self.gpu_selection: dict | None = None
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
        step_defs = [
            ("engine", _backend_label(self.backend), 10 if self.backend == "cuda" else 6),
            ("target", "Inkling 2 Mini target (Mainline GGUF)", 73),
            ("drafter", "Speculative drafter (DFlash2 / DSpark)", 12),
            ("verify", "Verify sizes and provenance", 5),
        ]
        if installer.install_needed():
            step_defs.append(("app", "Install Inkling Station & shortcuts", 2))
        self.steps = [
            {"id": sid, "label": label, "weight": weight, "status": "pending", "seconds": 0.0, "progress": None}
            for sid, label, weight in step_defs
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

    def install_app_only(self) -> None:
        """Update the installed Windows exe silently when models and engine are already ready."""
        if not installer.install_needed():
            return
        try:
            target = installer.install_app()
            self.log.add(f"--- App installed/updated: {target}", "step")
        except Exception as exc:
            self.log.add(f"WARNING: Could not update installed app ({exc}); continuing from current exe.", "warn")

    def check(self, preset_name: str | None = None, gpu_selection: dict | None = None) -> str:
        if self.config.mock:
            self.state = "off"
            return self.state

        if gpu_selection is None:
            try:
                rows = gpu.query_once(self.config.gpu_match, timeout=8.0, include_all=True)
                gpu_selection = gpu.select_relevant_gpu(
                    rows,
                    match=self.config.gpu_match,
                    requested_backend=self.config.backend,
                    vision=self.config.vision,
                )
            except Exception:
                gpu_selection = gpu.select_relevant_gpu(
                    [],
                    match=self.config.gpu_match,
                    requested_backend=self.config.backend,
                    vision=self.config.vision,
                )

        card = gpu_selection["card"]
        resolved_backend = gpu_selection["backend"]
        if preset_name is None:
            if not self.config.preset_explicit and card is not None:
                preset_name = gpu_selection["recommended_preset"]
                self.config.preset = preset_name
            else:
                preset_name = self.config.preset

        self.preset = preset_name
        self.backend = resolved_backend
        self.detected_gpu = card
        self.gpu_selection = gpu_selection

        install = provision.check_installation(self.config, preset_name, backend=resolved_backend)
        checks: list[dict] = []

        # 1. Relevant GPU & VRAM fit check
        if card and card.get("mem_total"):
            fit_card = fit_context(card["mem_total"] * 0.94, preset_name, vision=self.config.vision)
            checks.append({
                "label": "Relevant GPU",
                "ok": fit_card is not None,
                "warn": fit_card is None,
                "blocking": False,
                "detail": (
                    gpu_selection["reason"]
                    + ("" if fit_card else f" — preset '{preset_name}' exceeds VRAM; pick a smaller tier")
                ),
            })
        else:
            checks.append({
                "label": "Relevant GPU",
                "ok": True,
                "warn": True,
                "blocking": False,
                "detail": f"Could not read GPU VRAM yet (using {resolved_backend} backend)",
            })

        # 2. Disk space check
        models_dir = Path(self.location or suggest_location(self.config))
        probe = models_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        engine_gb = 0.7 if resolved_backend == "cuda" else 0.1
        needed_gb = round(
            provision.preset_download_bytes(preset_name, self.config.vision, self.config.spec_enabled) / 1e9 + engine_gb + 1.5,
            1,
        )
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

        # 3. Runtime check
        runtime_note = (
            "Will be downloaded (~660 MB, native CUDA 13.5 + cudart — no toolkit install)"
            if resolved_backend == "cuda"
            else "Will be downloaded (~40 MB, native Vulkan — no WSL needed)"
            if resolved_backend == "vulkan"
            else "Run ./build-llamacpp-rocm-gfx1030.sh on Linux first"
        )
        checks.append({
            "label": _backend_label(resolved_backend),
            "ok": install["llama_server_ok"],
            "warn": False,
            "blocking": resolved_backend == "rocm" and not install["llama_server_ok"],
            "detail": install["llama_server"] if install["llama_server_ok"] else runtime_note,
        })

        # 4. Model check
        missing = install["missing_models"]
        checks.append({
            "label": f"Models ({preset_name})",
            "ok": not missing,
            "warn": False,
            "blocking": False,
            "detail": "All files present and size-verified" if not missing else
                      "Missing: " + ", ".join(ARTIFACTS[k]["local"] for k in missing),
        })

        if install["ready"] and installer.install_needed():
            self.install_app_only()

        with self._lock:
            self.checks = checks
            self.state = "done" if install["ready"] else "needed"
        return self.state

    def disk_check_for_preset(self, preset_name: str, backend: str | None = None) -> str:
        """Return '' if preset_name is already installed or enough disk space is free, else an error message."""
        resolved_backend = backend or self.backend or "vulkan"
        install = provision.check_installation(self.config, preset_name, backend=resolved_backend)
        missing_bytes = sum(ARTIFACTS[k]["bytes"] for k in install["missing_models"])
        if not install["llama_server_ok"]:
            missing_bytes += 700_000_000 if resolved_backend == "cuda" else 60_000_000
        if missing_bytes <= 0:
            return ""
        models_dir = Path(self.location or suggest_location(self.config))
        probe = models_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            return f"The storage folder {probe} is not reachable."
        needed = missing_bytes + (1 << 30)  # download + 1 GiB safety headroom
        if free < needed:
            title = PRESETS[preset_name]["title"]
            return (
                f"Only {free / 1e9:.1f} GB free in {probe}. "
                f"{title} needs about {missing_bytes / 1e9:.1f} GB to download."
            )
        return ""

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
            self.config.preset_explicit = True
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
        backend = self.backend

        def log_progress(msg: str) -> None:
            self.log.add(msg, progress=msg.startswith("Downloading "))

        try:
            # 1. Engine (llama.cpp b12905 CUDA 13.5 or Vulkan)
            if provision.find_llama_server(self.config, backend=backend) is not None:
                self._set_step("engine", "skipped")
            else:
                self._set_step("engine", "active")
                provision.install_llama_cpp(
                    self.config,
                    backend=backend,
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

            # 3. Drafter (+ optional vision mmproj)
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
            result = provision.check_installation(self.config, preset_name, backend=backend)
            if not result["ready"]:
                raise RuntimeError("Verification failed: missing files after download.")
            self._set_step("verify", "done")

            # 5. Install Windows exe & shortcuts if running from an unpacked release exe
            if installer.install_needed():
                self._set_step("app", "active")
                try:
                    target = installer.install_app()
                    self.log.add(f"--- App installed: {target}", "step")
                    self._set_step("app", "done")
                except Exception as exc:
                    self.log.add(f"WARNING: App shortcut installation skipped ({exc}).", "warn")
                    self._set_step("app", "skipped")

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
            engine_gb = 0.66 if self.backend == "cuda" else 0.04
            dl_gb = round(
                provision.preset_download_bytes(self.preset, self.config.vision, self.config.spec_enabled) / 1e9 + engine_gb,
                1,
            )
            return {
                "state": self.state,
                "preset": self.preset,
                "backend": self.backend,
                "backend_label": _backend_label(self.backend),
                "location": self.location,
                "download_gb": dl_gb,
                "min_free_gb": max(MIN_FREE_GB, int(dl_gb) + 3),
                "checks": list(self.checks),
                "steps": steps_out,
                "error": self.error,
                "started_at": self.started_at,
                "fresh": self.fresh,
            }
