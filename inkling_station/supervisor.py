"""Start, supervise and stop the native llama-server process for Inkling 2 Mini (CUDA, Vulkan or ROCm).

Handles single-GPU pinning on multi-GPU hosts (e.g. RTX 5090 + RTX 3080 Ti) via
CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES and --split-mode none --main-gpu 0.
"""

from __future__ import annotations

import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from . import clients, gpu, provision
from .config import (
    ARTIFACTS,
    LLAMA_CPP_TAG,
    LOCAL_HOST,
    MODEL_ID,
    PRESETS,
    SUBAGENT_MODEL_ID,
    Config,
    compute_subagent_context,
    draft_kv_types,
    effective_batch_sizes,
    fit_context,
    preset_weights_gib,
    resolve_backend,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_POLL_NOISE = re.compile(r'"GET /(?:metrics|health|slots) HTTP')

PHASES = (
    ("prepare", "Check requirements & VRAM", None, 2),
    ("weights", "Load Inkling 2 Mini weights to GPU", re.compile(r"llama_model_load_from_file|load_tensors"), 14),
    ("drafter", "Load speculative drafter", re.compile(r"draft|speculative|dflash|dspark", re.I), 3),
    ("kv", "Allocate KV cache & SWA checkpoints", re.compile(r"llama_kv_cache|kv_self|context_size|n_ctx"), 3),
    ("api", "Start OpenAI-compatible API", re.compile(r"server is listening on|HTTP server listening|all slots are idle"), 2),
)

_READY_RE = re.compile(r"server is listening on|HTTP server listening|all slots are idle", re.I)
_FACT_CTX = re.compile(r"\bn_ctx\s*=\s*(\d+)")
_SLOT_LAUNCH_RE = re.compile(r"slot\s+launch_slot_:.*?\btask\s+(\d+)")
_SLOT_PREFILL_RE = re.compile(
    r"slot\s+print_timing:.*?prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([0-9.]+),\s*t\s*=\s*[0-9.]+\s*s\s*/\s*([0-9.]+)\s*tokens per second"
)
_SLOT_DECODE_RE = re.compile(
    r"slot\s+print_timing:.*?n_gen\s*=\s*(\d+),\s*tg\s*=\s*([0-9.]+)\s*t/s,\s*tg_3s\s*=\s*([0-9.]+)\s*t/s"
)
_SLOT_RELEASE_RE = re.compile(r"slot\s+release:.*?stop processing:\s*n_tokens\s*=\s*(\d+)")

_HINTS = (
    (re.compile(r"failed to add token 200\d\d\d|GGML_ABORT", re.I),
     "Inkling 2 Mini DFlash2 requires llama.cpp >= b12905 (PR #33073) and the updated maternion drafter (200,058 vocab)."),
    (re.compile(r"markov_w1\.weight.*wrong shape", re.I),
     "Wrong DSpark file format: mainline llama.cpp requires Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file."),
    (re.compile(r"out of memory|failed to allocate|VK_ERROR_OUT_OF_DEVICE_MEMORY|hipErrorOutOfMemory|CUDA error: out of memory", re.I),
     "Not enough free VRAM on the GPU. Close other GPU apps or pick a smaller preset."),
    (re.compile(r"CUDA driver version is insufficient|cublas.*not found|cudart.*not found", re.I),
     "CUDA 13.5 runtime mismatch: update your NVIDIA driver or switch to --backend vulkan."),
    (re.compile(r"createDevice:\s*ErrorInitializationFailed", re.I),
     "GPU driver refused device creation (ErrorInitializationFailed). Close unused GPU apps, press Win+Ctrl+Shift+B to reset the driver, or reboot."),
    (re.compile(r"DeviceLostError|VK_ERROR_DEVICE_LOST", re.I),
     "Vulkan driver timeout (TDR). Update your GPU driver or lower ubatch-size."),
    (re.compile(r"address already in use|bind.*failed", re.I),
     "The API port is already in use."),
)


def describe_exit_code(code: int, backend: str, output_lines: int = 0) -> str:
    """Translate cryptic Windows NTSTATUS crash codes into actionable messages."""
    u32 = code & 0xFFFFFFFF
    if u32 == 0xC0000005:
        if backend == "cuda" and output_lines == 0:
            return (
                "llama-server crashed before producing output (0xC0000005 Access Violation in nvcuda64.dll during CUDA init). "
                "This happens when too many GPU-accelerated apps exhaust NVIDIA driver contexts or the display driver is wedged. "
                "Close unused GPU apps, press Win+Ctrl+Shift+B to reset the driver, or reboot Windows."
            )
        return f"llama-server crashed with a memory access violation (0xC0000005, code {code})."
    if u32 == 0xC0000135:
        return f"llama-server could not start because a required DLL was not found (0xC0000135, code {code}). Re-run Setup or install the Visual C++ Redistributable."
    if u32 == 0xC000001D:
        return f"llama-server crashed with an unsupported CPU instruction (0xC000001D, code {code})."
    if u32 == 0xC0000409:
        return f"llama-server aborted abnormally (0xC0000409, code {code})."
    return f"llama-server exited with code {code}."


def http_get(url: str, timeout: float = 2.0, api_key: str = "") -> tuple[int, bytes]:
    headers = {"Accept": "*/*"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read()
        finally:
            exc.close()


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class LogBuffer:
    def __init__(self, size: int = 3000) -> None:
        self._lines: deque[dict] = deque(maxlen=size)
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def seq(self) -> int:
        return self._seq

    def add(self, text: str, level: str | None = None, progress: bool = False) -> None:
        text = _ANSI.sub("", text).rstrip()
        if not text:
            return
        if level is None:
            if re.search(r"\bERROR\b|Traceback|Error:|Exception|GGML_ABORT|failed to allocate", text, re.I):
                level = "error"
            elif re.search(r"\bWARN(?:ING)?\b", text, re.I):
                level = "warn"
            elif text.startswith(("===", "---")):
                level = "step"
            else:
                level = "info"
        with self._lock:
            if progress and self._lines and self._lines[-1].get("progress"):
                self._lines.pop()
            self._seq += 1
            self._lines.append({
                "seq": self._seq,
                "t": round(time.time(), 3),
                "text": text[:2000],
                "level": level,
                "progress": progress,
            })

    def since(self, seq: int, limit: int = 400) -> list[dict]:
        with self._lock:
            lines = [line for line in self._lines if line["seq"] > seq]
        return lines[-limit:]

    def errors(self, count: int = 6) -> list[str]:
        with self._lock:
            return [line["text"] for line in self._lines if line["level"] == "error"][-count:]


_DEVICE_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+):\s*(.+?)\s*(?:\([^)]*\))?\s*$")


def parse_ggml_devices(output: str) -> list[tuple[str, str]]:
    """Parse `llama-server --list-devices` output into [(device_id, description), ...]."""
    devices: list[tuple[str, str]] = []
    for raw in output.splitlines():
        line = _ANSI.sub("", raw).strip()
        if not line or line.lower().startswith("available devices"):
            continue
        match = _DEVICE_LINE.match(line)
        if not match:
            continue
        dev_id, desc = match.group(1), match.group(2).strip()
        if any(dev_id.lower().startswith(p) for p in ("vulkan", "cuda", "rocm", "hip", "sycl", "metal")):
            devices.append((dev_id, desc))
    return devices


def match_ggml_device(devices: list[tuple[str, str]], card_name: str, backend: str) -> str | None:
    """Pick the ggml --device ID matching the selected GPU name and backend."""
    if not devices or not card_name:
        return None
    prefixes = {
        "vulkan": ("vulkan",),
        "rocm": ("rocm", "hip"),
        "cuda": ("cuda",),
    }.get(backend, ())
    pool = [(d, desc) for d, desc in devices if not prefixes or d.lower().startswith(prefixes)]
    if not pool:
        return None
    target = card_name.lower()
    # Exact substring match first
    for dev_id, desc in pool:
        if target in desc.lower() or desc.lower() in target:
            return dev_id
    # Token-overlap fallback (e.g. "AMD Radeon RX 6800 XT" vs "Radeon RX 6800 XT (RADV NAVI21)")
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", target) if len(tok) >= 2 and tok not in ("nvidia", "geforce", "amd", "radeon", "graphics")]
    if tokens:
        scored = sorted(
            ((sum(1 for tok in tokens if tok in desc.lower()), dev_id) for dev_id, desc in pool),
            key=lambda item: -item[0],
        )
        if scored and scored[0][0] > 0:
            return scored[0][1]
    return None


def resolve_ggml_device(server_bin: Path, card: dict | None, backend: str) -> str | None:
    """Query `llama-server --list-devices` to pin the exact Vulkan/ROCm GPU on multi-GPU or iGPU+dGPU hosts."""
    if backend not in ("vulkan", "rocm") or not card or not card.get("name") or not server_bin.is_file():
        return None
    env = dict(os.environ)
    if backend == "rocm" and sys.platform != "win32":
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    elif backend == "vulkan" and sys.platform == "win32":
        # Prevent gaming overlays (RTSS, OBS, Steam, GOG) from crashing headless vulkan-1.dll compute processes
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        result = subprocess.run(
            [str(server_bin), "--list-devices"],
            capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    devices = parse_ggml_devices((result.stdout or "") + "\n" + (result.stderr or ""))
    return match_ggml_device(devices, card["name"], backend)


_KV_SUPPORT_CACHE: dict[tuple[str, float, str], bool] = {}


def server_supports_kv_type(server_bin: Path, kv_type: str, backend: str = "cuda") -> bool:
    """Check whether `llama-server --help` advertises `kv_type` (e.g. 'nvfp4') for --cache-type-k."""
    if kv_type in ("f16", "f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f8_e4m3"):
        return True
    if not server_bin.is_file():
        return False
    try:
        mtime = server_bin.stat().st_mtime
    except OSError:
        mtime = 0.0
    cache_key = (str(server_bin), mtime, kv_type)
    cached = _KV_SUPPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    env = dict(os.environ)
    if backend == "cuda" and sys.platform != "win32":
        lib_dir = str(server_bin.parent)
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_dir
    elif backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        res = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW, env=env,
        )
        text = (res.stdout or "") + "\n" + (res.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return False
    m = re.search(r"--cache-type-k\b[^\n]*\n(?:[ \t]+[^\n]*\n){0,4}", text)
    block = m.group(0) if m else text
    supported = re.search(rf"\b{re.escape(kv_type)}\b", block) is not None
    _KV_SUPPORT_CACHE[cache_key] = supported
    return supported


def build_command(
    config: Config,
    server_bin: Path,
    preset_name: str,
    context: int,
    kv_k: str,
    kv_v: str,
    backend: str | None = None,
    gpu_index: int | None = None,
    device_id: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the verified llama.cpp b12905 llama-server command line and environment."""
    resolved_backend = backend or ("vulkan" if config.backend == "auto" else config.backend)
    preset = PRESETS[preset_name]
    models_dir = config.resolved_models_dir()
    target_path = models_dir / ARTIFACTS[preset["target"]]["local"]

    host = config.bind_host
    slots = max(1, int(config.slots))
    aliases = f"{MODEL_ID},{SUBAGENT_MODEL_ID}" if (config.main_first and slots > 1) else MODEL_ID
    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
        "--n-gpu-layers", "99",
        "--split-mode", "none",
        "--main-gpu", "0",
    ]
    if slots > 1:
        # Share one unified KV pool across concurrent slots / subagents instead of statically splitting context
        cmd += ["--kv-unified"]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id:
        cmd += ["--device", device_id]
    batch_size, ubatch_size = effective_batch_sizes(preset_name, context)
    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        # Host-RAM prefix cache and SWA-1024 checkpoints for fast warm tool turns
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        # Inkling 2 Mini template, reasoning and optimized sampling:
        # --backend-sampling + minimal sampler chain avoids 200K-vocab CPU penalty/DRY passes
        "--jinja",
        "--reasoning", "on",
        "--reasoning-effort", config.reasoning_effort,
        "--backend-sampling",
        "--samplers", "top_k;top_p;temperature",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "64",
        "--min-p", "0.0",
        "--repeat-penalty", "1.0",
        "--metrics",
    ]

    if config.vision:
        mmproj_path = models_dir / ARTIFACTS["mmproj_f16"]["local"]
        cmd += ["--mmproj", str(mmproj_path)]

    if config.spec_enabled and preset.get("spec_type"):
        draft_max = config.effective_draft_tokens(preset_name)
        cmd += ["--spec-type", preset["spec_type"]]
        drafter_key = preset.get("drafter")
        if drafter_key:
            drafter_path = models_dir / ARTIFACTS[drafter_key]["local"]
            draft_k, draft_v = draft_kv_types(kv_k, kv_v, preset["spec_type"])
            cmd += [
                "--spec-draft-model", str(drafter_path),
                "--n-gpu-layers-draft", "99",
                "--spec-draft-type-k", draft_k,
                "--spec-draft-type-v", draft_v,
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip())

    env = dict(os.environ)
    if resolved_backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        # Blackwell/Hopper kernel overlap (PDL) and CUDA graph optimization (measured +15% round rate on RTX 5090).
        # Chunk size 4096 collapses 24 inter-graph transitions on Inkling 2 Mini down to 3 chunks (-0.3 ms/rnd).
        env.setdefault("GGML_CUDA_PDL", "1")
        env.setdefault("GGML_CUDA_GRAPH_OPT", "1")
        env.setdefault("GGML_CUDA_GRAPH_CHUNK_SIZE", "4096")
        if sys.platform != "win32":
            lib_dir = str(server_bin.parent)
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_dir
    elif resolved_backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    elif resolved_backend == "rocm" and sys.platform != "win32":
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return cmd, env


class Supervisor:
    """Manage the lifecycle of the native llama-server process."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.log = LogBuffer()
        self.state = "idle"  # idle | stopped | preflight | starting | ready | stopping | blocked | failed
        self.preset = config.preset
        self.backend = "vulkan" if config.backend == "auto" else config.backend
        self.gpu_label = ""
        self.context = config.effective_target_context(config.preset)
        self.kv_k, self.kv_v = config.effective_kv(config.preset)
        self.slots = config.slots
        self.subagent_context = 0
        self.subagent_fits = False
        self.before_start = None
        self.fit_info: dict | None = None
        self.last_command: list[str] = []
        self.message = ""
        self.error: dict | None = None
        self.warnings: list[str] = []
        self.preflight: list[dict] = []
        self.gpu_processes: list[dict] = []
        self.facts: dict = {"llama_build": LLAMA_CPP_TAG, "kv_tokens": None, "backend": self.backend}
        self.clients: dict = {}
        self.generation = 0
        self.started_at = 0.0
        self.ready_at = 0.0
        self.external = False
        self._phase_index = 0
        self._phase_start: dict[int, float] = {}
        self._phase_done: dict[int, float] = {}
        self._slot: dict = {
            "active": False,
            "phase": "idle",
            "task_id": None,
            "n_gen": None,
            "tg_avg": None,
            "tg_3s": None,
            "prefill_tps": None,
            "prefill_tokens": None,
            "prefill_progress": None,
            "updated_at": 0.0,
        }
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def live_slot(self) -> dict:
        with self._lock:
            return dict(self._slot)

    def _reset_slot(self) -> None:
        with self._lock:
            self._slot = {
                "active": False,
                "phase": "idle",
                "task_id": None,
                "n_gen": None,
                "tg_avg": None,
                "tg_3s": None,
                "prefill_tps": None,
                "prefill_tokens": None,
                "prefill_progress": None,
                "updated_at": 0.0,
            }

    def _parse_slot_line(self, line: str) -> None:
        now = time.time()
        m_dec = _SLOT_DECODE_RE.search(line)
        if m_dec:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "decode",
                    "n_gen": int(m_dec.group(1)),
                    "tg_avg": float(m_dec.group(2)),
                    "tg_3s": float(m_dec.group(3)),
                    "updated_at": now,
                })
            return
        m_pf = _SLOT_PREFILL_RE.search(line)
        if m_pf:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "prefill",
                    "prefill_tokens": int(m_pf.group(1)),
                    "prefill_progress": float(m_pf.group(2)),
                    "prefill_tps": float(m_pf.group(3)),
                    "updated_at": now,
                })
            return
        m_launch = _SLOT_LAUNCH_RE.search(line)
        if m_launch:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "prefill",
                    "task_id": int(m_launch.group(1)),
                    "n_gen": 0,
                    "tg_avg": None,
                    "tg_3s": None,
                    "prefill_tps": None,
                    "prefill_tokens": 0,
                    "prefill_progress": 0.0,
                    "updated_at": now,
                })
            return
        if _SLOT_RELEASE_RE.search(line):
            with self._lock:
                self._slot["active"] = False
                self._slot["phase"] = "idle"
                self._slot["updated_at"] = now

    def snapshot(self) -> dict:
        with self._lock:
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
                "fit": self.fit_info,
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
                "command": list(self.last_command),
            }

    def phases(self) -> list[dict]:
        now = time.time()
        out = []
        with self._lock:
            p_idx = self._phase_index
            has_drafter = bool(self.config.spec_enabled and PRESETS[self.preset].get("drafter"))
            for idx, (key, label, _, typical) in enumerate(PHASES):
                if key == "drafter" and not has_drafter:
                    status = "skipped"
                    sec = 0.0
                elif idx < p_idx:
                    status = "done"
                    sec = self._phase_done.get(idx, 0.0)
                elif idx == p_idx:
                    status = "active"
                    sec = max(0.0, now - self._phase_start.get(idx, self.started_at or now))
                else:
                    status = "pending"
                    sec = 0.0
                out.append({
                    "key": key,
                    "label": label,
                    "status": status,
                    "typical": typical,
                    "seconds": round(sec, 1),
                })
        return out

    def _enter_phase(self, idx: int) -> None:
        now = time.time()
        with self._lock:
            if idx <= self._phase_index:
                return
            for prev in range(self._phase_index, idx):
                start_t = self._phase_start.get(prev, self.started_at or now)
                self._phase_done.setdefault(prev, max(0.1, now - start_t))
            self._phase_index = idx
            self._phase_start[idx] = now

    def refresh_clients(self, write: bool = False) -> dict:
        if self.config.mock:
            return self.clients
        preset = PRESETS[self.preset]
        report = clients.sync_all(
            self.config.api_base_url,
            self.context,
            preset["variant"],
            vision=self.config.vision,
            write=write and self.config.register_clients,
            gpu_label=self.gpu_label,
            slots=self.slots,
            api_key=self.config.api_key,
            key_file=self.config.key_file_path,
            subagent=self.subagent_context,
            reasoning_effort=self.config.reasoning_effort,
            agents=self.config.agents,
        )
        with self._lock:
            self.clients = report
        return report

    def check_external(self) -> bool:
        try:
            host = LOCAL_HOST if self.config.bind_host in (LOCAL_HOST, "0.0.0.0") else self.config.bind_host
            status, _ = http_get(
                f"http://{host}:{self.config.api_port}/health",
                timeout=1.2,
                api_key=self.config.api_key,
            )
            if status == 200:
                with self._lock:
                    self.state = "ready"
                    self.external = True
                    self.ready_at = time.time()
                    self.generation += 1
                self.refresh_clients(write=False)
                self.log.add("Detected an already running llama-server on the API port.", "step")
                return True
        except (OSError, urllib.error.URLError):
            pass
        return False

    def external_gone(self) -> None:
        with self._lock:
            if self.external:
                self.external = False
                self.state = "stopped"
                self.message = "The external server stopped"

    def mark_ready(self) -> None:
        now = time.time()
        with self._lock:
            if self.state != "starting":
                return
            for prev in range(self._phase_index, len(PHASES)):
                start_t = self._phase_start.get(prev, self.started_at or now)
                self._phase_done.setdefault(prev, max(0.1, now - start_t))
            self._phase_index = len(PHASES)
            self.state = "ready"
            self.ready_at = now
        self.refresh_clients(write=True)
        elapsed = round(self.ready_at - self.started_at, 1) if self.started_at else 0
        self.log.add(
            f"=== Inkling 2 Mini ready in {elapsed} s ({self.context:,} context, {self.kv_k}/{self.kv_v} KV, {self.backend}).",
            "step",
        )

    def start(self, preset_name: str | None = None, force: bool = False) -> bool:
        with self._lock:
            if self.state in ("preflight", "starting", "ready", "stopping"):
                return False
            if preset_name and preset_name in PRESETS:
                self.preset = preset_name
                self.config.preset = preset_name
            self.state = "preflight"
            self.message = ""
            self.error = None
            self.warnings = []
            self.preflight = []
            self.gpu_processes = []
            self._phase_index = 0
            self._phase_start = {0: time.time()}
            self._phase_done = {}
            self.started_at = time.time()
            self.ready_at = 0.0
            self.external = False
            self.generation += 1
        threading.Thread(target=self._run_start, args=(force,), name="server-start", daemon=True).start()
        return True

    def _block(self, title: str, checks: list[dict], forceable: bool = False, hogs: list[dict] | None = None) -> None:
        with self._lock:
            self.state = "blocked"
            self.preflight = checks
            self.gpu_processes = hogs or []
            self.error = {"title": title, "detail": "", "raw": "", "forceable": forceable}
        self.log.add(f"WARNING: {title}", "warn")

    def _fail(self, title: str, detail: str, raw: str = "") -> None:
        with self._lock:
            self.state = "failed"
            self.error = {"title": title, "detail": detail, "raw": raw, "forceable": False}
        self.log.add(f"ERROR: {title}: {detail}", "error")

    def _run_start(self, force: bool = False) -> None:
        if self.before_start is not None:
            self.before_start()
        preset_name = self.preset
        preset = PRESETS[preset_name]
        checks: list[dict] = []

        # 1. Detect all GPUs, rank relevant GPU, and resolve backend (CUDA on NVIDIA, Vulkan/ROCm on AMD)
        card = None
        selection = None
        try:
            rows = gpu.query_once(self.config.gpu_match, timeout=8.0, include_all=True)
            selection = gpu.select_relevant_gpu(
                rows,
                match=self.config.gpu_match,
                requested_backend=self.config.backend,
                vision=self.config.vision,
            )
            card = selection["card"]
            if selection["reason"]:
                self.log.add(f"=== GPU selection: {selection['reason']}", "step")
        except Exception as exc:
            self.warnings.append(f"GPU preflight skipped ({exc}); using default context.")

        backend = selection["backend"] if selection else resolve_backend(self.config.backend, card)
        gpu_idx = card["index"] if (card and card.get("vendor") == "nvidia") else None
        with self._lock:
            self.backend = backend
            self.gpu_label = gpu.short_name(card) if card else ""
            self.facts["backend"] = backend

        # 2. Binary & models
        install = provision.check_installation(self.config, preset_name, backend=backend)
        checks.append({
            "label": f"llama-server ({LLAMA_CPP_TAG} {backend})",
            "ok": install["llama_server_ok"],
            "detail": install["llama_server"] if install["llama_server_ok"] else "Missing — run Setup first",
        })
        missing = install["missing_models"]
        checks.append({
            "label": f"Models ({preset_name})",
            "ok": not missing,
            "detail": "Present and size-verified" if not missing else
                      "Missing: " + ", ".join(ARTIFACTS[k]["local"] for k in missing),
        })

        # 3. Port check
        port_busy = _port_open(self.config.api_port)
        if port_busy and self.check_external():
            return
        checks.append({
            "label": f"API port {self.config.api_port}",
            "ok": not port_busy,
            "detail": "Free" if not port_busy else f"Port {self.config.api_port} is already in use by another program",
        })

        if not install["llama_server_ok"] or missing or port_busy:
            self._block("Cannot start yet", checks, forceable=False)
            return

        # 4. VRAM context fitting (prevents Windows WDDM GPU paging)
        target_ctx = self.config.effective_target_context(preset_name)
        chosen_ctx = target_ctx
        chosen_k, chosen_v = self.config.effective_kv(preset_name)
        kv_override = None if self.config.kv_cache == "auto" else (chosen_k, chosen_v)
        slots = max(1, int(self.config.slots))
        fit_result = None
        if self.config.fit_context and card and card.get("mem_free") is not None:
            free_mib = float(card["mem_free"])
            total_mib = float(card.get("mem_total") or 0)
            fit_result = fit_context(
                free_mib,
                preset_name,
                max_context=target_ctx,
                vision=self.config.vision,
                kv_override=kv_override,
                slots=slots,
                spec_enabled=self.config.spec_enabled,
            )
            if fit_result is None:
                hogs = gpu.gpu_processes(max_mib=total_mib or 32768)
                min_gib = preset_weights_gib(preset_name, vision=self.config.vision) + 0.9
                checks.append({
                    "label": "Free VRAM",
                    "ok": False,
                    "detail": (
                        f"{free_mib / 1024:.1f} GiB free on {card['name']} "
                        f"(preset '{preset_name}' needs at least ~{min_gib:.1f} GiB)"
                    ),
                })
                if not force:
                    self._block("Not enough free VRAM", checks, forceable=True, hogs=hogs)
                    return
                self.warnings.append("Started anyway despite tight VRAM — watch for Windows GPU paging.")
            else:
                chosen_ctx = fit_result["context"]
                chosen_k = fit_result["kv_k"]
                chosen_v = fit_result["kv_v"]
                checks.append({
                    "label": "Free VRAM",
                    "ok": True,
                    "detail": f"{free_mib / 1024:.1f} GiB free on {card['name']} → {chosen_ctx:,} tokens ({chosen_k}/{chosen_v} KV)",
                })
                if chosen_ctx < target_ctx:
                    self.warnings.append(
                        f"Context reduced from {target_ctx:,} to {chosen_ctx:,} tokens "
                        f"({free_mib / 1024:.1f} GiB free) to avoid Windows GPU paging."
                    )
                if fit_result.get("kv_downgraded"):
                    self.warnings.append("KV cache lowered to q4_0/q4_0 so the model stays fully in VRAM.")

        sub_ctx, sub_fits = compute_subagent_context(chosen_ctx, slots, self.config.main_first)
        clients.write_key_file(self.config.key_file_path, self.config.api_key)

        server_bin = Path(install["llama_server"])
        if "nvfp4" in (chosen_k, chosen_v) and not server_supports_kv_type(server_bin, "nvfp4", backend=backend):
            orig_pair = f"{chosen_k}/{chosen_v}"
            chosen_k = "q4_0" if chosen_k == "nvfp4" else chosen_k
            chosen_v = "q4_0" if chosen_v == "nvfp4" else chosen_v
            self.warnings.append(
                f"Active llama-server ({backend}) does not support NVFP4 KV cache ({orig_pair}); "
                f"falling back to {chosen_k}/{chosen_v}. Use the Windows CUDA 13.5 NVFP4 build or apply patches/llamacpp-b12910-nvfp4-kv.patch."
            )
        device_id = resolve_ggml_device(server_bin, card, backend)
        cmd, env = build_command(
            self.config,
            server_bin,
            preset_name,
            chosen_ctx,
            chosen_k,
            chosen_v,
            backend=backend,
            gpu_index=gpu_idx,
            device_id=device_id,
        )

        with self._lock:
            self.preflight = checks
            self.context = chosen_ctx
            self.kv_k = chosen_k
            self.kv_v = chosen_v
            self.slots = slots
            self.subagent_context = sub_ctx
            self.subagent_fits = sub_fits
            self.fit_info = fit_result
            self.last_command = cmd
            self.facts["kv_tokens"] = chosen_ctx
            self.facts["kv_type"] = f"{chosen_k}/{chosen_v}"
            self.state = "starting"
        self._enter_phase(1)

        gpu_note = f", GPU #{gpu_idx} ({card['name']})" if (card and gpu_idx is not None) else (f", {card['name']}" if card else "")
        slot_note = f", {slots} unified slots" if slots > 1 else ""
        sub_note = f", subagents up to {sub_ctx:,} tokens ({SUBAGENT_MODEL_ID})" if sub_ctx else ""
        self.log.add(
            f"=== Starting llama-server ({preset['label']}, {backend}{gpu_note}, context {chosen_ctx:,}, KV {chosen_k}/{chosen_v}{slot_note}{sub_note})",
            "step",
        )
        self.log.add("--- Command: " + " ".join(cmd), "info")

        max_attempts = 2 if (backend == "cuda" and os.name == "nt") else 1
        code = 0
        output_lines = 0
        for attempt in range(max_attempts):
            self._reset_slot()
            output_lines = 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=NO_WINDOW,
                )
            except OSError as exc:
                self._fail("Could not launch llama-server", str(exc))
                return

            with self._lock:
                self._process = proc

            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                output_lines += 1
                if _POLL_NOISE.search(line):
                    continue
                self.log.add(line)
                self._parse_slot_line(line)
                m_ctx = _FACT_CTX.search(line)
                if m_ctx:
                    with self._lock:
                        self.facts["kv_tokens"] = int(m_ctx.group(1))
                for idx, (_, _, pattern, _) in enumerate(PHASES):
                    if pattern and pattern.search(line):
                        self._enter_phase(idx)
                if _READY_RE.search(line):
                    self.mark_ready()
                for hint_re, hint_text in _HINTS:
                    if hint_re.search(line) and hint_text not in self.warnings:
                        self.warnings.append(hint_text)

            code = proc.wait()
            with self._lock:
                still_starting = self.state == "starting"
            if (
                attempt + 1 < max_attempts
                and still_starting
                and (code & 0xFFFFFFFF) == 0xC0000005
                and output_lines == 0
            ):
                self.log.add(
                    "WARNING: llama-server hit a transient CUDA init error (0xC0000005) — retrying once in 2 s ...",
                    "warn",
                )
                time.sleep(2.0)
                continue
            break

        self._reset_slot()
        with self._lock:
            was_running = self.state in ("starting", "ready")
            self._process = None
            if was_running and code != 0:
                detail = self.warnings[-1] if self.warnings else describe_exit_code(code, backend, output_lines)
                raw_tail = "\n".join(self.log.errors(5))
                if not raw_tail and output_lines == 0:
                    raw_tail = f"No stdout/stderr was emitted before exit (code {code}, 0x{code & 0xFFFFFFFF:08X})."
                self.state = "failed"
                self.error = {"title": "The server stopped with an error", "detail": detail, "raw": raw_tail, "forceable": False}
            elif self.state not in ("failed", "blocked"):
                self.state = "stopped"
                self.message = "Stopped"
        self.log.add(f"=== llama-server exited (code {code})", "step")

    def stop(self) -> None:
        with self._lock:
            proc = self._process
            if self.external:
                self.external = False
                self.state = "stopped"
                self.message = "Detached from external server"
                return
            if proc is None or proc.poll() is not None:
                self.state = "stopped"
                self.message = "Stopped"
                return
            self.state = "stopping"
        self.log.add("--- Stopping llama-server ...", "step")
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        except OSError:
            pass
        with self._lock:
            self.state = "stopped"
            self.message = "Stopped"

    def shutdown(self) -> None:
        self.stop()
