"""Idempotent downloader and provisioner for llama.cpp b12905 (CUDA 13.5 & Vulkan) and Inkling 2 Mini GGUFs.

Standard library only: resumable HTTP Range downloads, exact size verification,
cancellation support and download-provenance.json tracking.

Separate binary directories per backend:
- bin/b12905-cuda/    (NVIDIA RTX 5090 / SM120+: llama.cpp CUDA 13.5 + bundled cudart libs)
- bin/b12905-vulkan/  (AMD RX 6800 XT / universal Vulkan path)
- bin/rocm-gfx1030/   (optional custom Linux ROCm/HIP build via build-llamacpp-rocm-gfx1030.sh)
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import __version__
from .config import (
    ARTIFACTS,
    LLAMA_CPP_LINUX_CUDA_ASSET,
    LLAMA_CPP_LINUX_CUDART_ASSET,
    LLAMA_CPP_LINUX_VULKAN_ASSET,
    LLAMA_CPP_TAG,
    LLAMA_CPP_WIN_CUDA_ASSET,
    LLAMA_CPP_WIN_CUDA_NVFP4_ASSET,
    LLAMA_CPP_WIN_CUDA_NVFP4_URL,
    LLAMA_CPP_WIN_CUDART_ASSET,
    LLAMA_CPP_WIN_VULKAN_ASSET,
    PRESETS,
    Config,
)

USER_AGENT = f"inkling-station/{__version__}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


class DownloadCancelled(Exception):
    """Raised when the user cancels setup mid-download."""


def hf_resolve_url(repo: str, rev: str, remote_path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{remote_path}?download=true"


def llama_release_assets(backend: str, tag: str = LLAMA_CPP_TAG, *, prefer_nvfp4_kv: bool = True) -> list[tuple[str, str]]:
    """Return [(url, asset_name), ...] for the selected backend and OS."""
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
    if backend == "cuda":
        if os.name == "nt" and prefer_nvfp4_kv and tag == LLAMA_CPP_TAG:
            return [(LLAMA_CPP_WIN_CUDA_NVFP4_URL, LLAMA_CPP_WIN_CUDA_NVFP4_ASSET)]
        assets = (
            [LLAMA_CPP_WIN_CUDA_ASSET, LLAMA_CPP_WIN_CUDART_ASSET]
            if os.name == "nt"
            else [LLAMA_CPP_LINUX_CUDA_ASSET, LLAMA_CPP_LINUX_CUDART_ASSET]
        )
    else:
        assets = [LLAMA_CPP_WIN_VULKAN_ASSET if os.name == "nt" else LLAMA_CPP_LINUX_VULKAN_ASSET]
    return [(f"{base}/{name}", name) for name in assets]


def backend_bin_dir(config: Config, backend: str) -> Path:
    if backend == "rocm":
        return config.resolved_bin_dir() / "rocm-gfx1030"
    return config.resolved_bin_dir() / f"{LLAMA_CPP_TAG}-{backend}"


def _cuda_runtime_present(server_path: Path) -> bool:
    """Verify bundled cudart/cublas libraries sit alongside llama-server for CUDA builds."""
    folder = server_path.parent
    patterns = ("cudart64_*.dll", "cublas64_*.dll") if os.name == "nt" else ("libcudart.so*", "libcublas.so*")
    return any(list(folder.glob(pat)) for pat in patterns)


def find_llama_server(config: Config, backend: str = "vulkan") -> Path | None:
    """Locate llama-server for the backend: 1) explicit path, 2) bin/<tag>-<backend>/, 3) PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if config.llama_server_bin:
        p = Path(config.llama_server_bin)
        return p if p.is_file() else None

    target_dir = backend_bin_dir(config, backend)
    if target_dir.is_dir():
        for candidate in [target_dir / exe, *target_dir.rglob(exe)]:
            if candidate.is_file():
                if backend == "cuda" and not _cuda_runtime_present(candidate):
                    return None
                return candidate

    if backend == "vulkan":
        legacy = config.resolved_bin_dir() / LLAMA_CPP_TAG
        if legacy.is_dir():
            for candidate in [legacy / exe, *legacy.rglob(exe)]:
                if candidate.is_file():
                    return candidate

    on_path = shutil.which(exe)
    return Path(on_path) if on_path else None


def required_artifacts(preset_name: str, vision: bool = False, spec_enabled: bool = True) -> list[str]:
    preset = PRESETS[preset_name]
    keys = [preset["target"]]
    if spec_enabled and preset.get("drafter"):
        keys.append(preset["drafter"])
    if vision:
        keys.append("mmproj_f16")
    return keys


def preset_download_bytes(preset_name: str, vision: bool = False, spec_enabled: bool = True) -> int:
    return sum(ARTIFACTS[k]["bytes"] for k in required_artifacts(preset_name, vision=vision, spec_enabled=spec_enabled))


def check_installation(config: Config, preset_name: str | None = None, backend: str = "vulkan") -> dict:
    preset_name = preset_name or config.preset
    server = find_llama_server(config, backend=backend)
    models_dir = config.resolved_models_dir()
    files: list[dict] = []
    missing_models: list[str] = []
    for key in required_artifacts(preset_name, vision=config.vision, spec_enabled=config.spec_enabled):
        art = ARTIFACTS[key]
        local_path = models_dir / art["local"]
        actual = local_path.stat().st_size if local_path.is_file() else 0
        ok = actual == art["bytes"]
        if not ok:
            missing_models.append(key)
        files.append({
            "key": key,
            "role": art["role"],
            "path": str(local_path),
            "expected_bytes": art["bytes"],
            "actual_bytes": actual,
            "ok": ok,
        })
    return {
        "preset": preset_name,
        "backend": backend,
        "llama_server": str(server) if server else None,
        "llama_server_ok": server is not None,
        "models": files,
        "missing_models": missing_models,
        "ready": (server is not None) and not missing_models,
    }


def download_file(
    url: str,
    dest: Path,
    expected_bytes: int | None = None,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    label: str | None = None,
) -> Path:
    """Download a file resumably and move it atomically into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        size = dest.stat().st_size
        if on_bytes:
            on_bytes(size, size)
        if progress:
            progress(f"Already present: {dest.name} ({size / 1e9:.2f} GB)")
        return dest

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if expected_bytes is not None and existing > expected_bytes:
        part.unlink(missing_ok=True)
        existing = 0

    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    name = label or dest.name
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
        content_len = resp.headers.get("Content-Length")
        total = (existing + int(content_len)) if content_len and content_len.isdigit() else (expected_bytes or 0)
        mode = "ab" if existing > 0 else "wb"
        written = existing
        t0 = time.monotonic()
        last_report = 0.0
        if on_bytes and total:
            on_bytes(written, total)
        with part.open(mode) as out:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise DownloadCancelled("Setup cancelled by user.")
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 0.4 or (total and written >= total):
                    last_report = now
                    if on_bytes and total:
                        on_bytes(written, total)
                    if progress:
                        elapsed = max(0.1, now - t0)
                        mbps = (written - existing) / elapsed / (1024 * 1024)
                        if total:
                            pct = written / total * 100
                            progress(f"Downloading {name}: {pct:5.1f}% ({written / 1e9:.2f}/{total / 1e9:.2f} GB · {mbps:.1f} MB/s)")
                        else:
                            progress(f"Downloading {name}: {written / 1e6:.1f} MB ({mbps:.1f} MB/s)")

    if expected_bytes is not None and part.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"{dest.name}: size mismatch ({part.stat().st_size} instead of {expected_bytes} bytes)"
        )
    os.replace(part, dest)
    if on_bytes:
        final_size = dest.stat().st_size
        on_bytes(final_size, final_size)
    return dest


def _extract_archive(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(target_dir)


def _flatten_libs_next_to_server(server: Path, root: Path) -> None:
    """Copy extracted cudart DLLs/SOs beside llama-server if an archive nests them in a subdirectory."""
    server_dir = server.parent
    exts = (".dll",) if os.name == "nt" else (".so",)
    for item in root.rglob("*"):
        if not item.is_file() or item.parent == server_dir:
            continue
        if any(ext in item.name for ext in exts):
            dest = server_dir / item.name
            if not dest.exists():
                shutil.copy2(item, dest)


def install_llama_cpp(
    config: Config,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download and extract the pinned llama.cpp release (CUDA 13.5 + cudart, or Vulkan)."""
    existing = find_llama_server(config, backend=backend)
    if existing is not None:
        if progress:
            progress(f"llama-server ({backend}) already present: {existing}")
        return existing
    if backend == "rocm":
        raise RuntimeError("ROCm build for gfx1030 is not downloaded automatically — run ./build-llamacpp-rocm-gfx1030.sh first.")

    assets = llama_release_assets(backend, LLAMA_CPP_TAG)
    bin_dir = config.resolved_bin_dir()
    target_dir = backend_bin_dir(config, backend)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        for url, asset in assets:
            archive = bin_dir / asset
            if progress:
                progress(f"=== Downloading llama.cpp {LLAMA_CPP_TAG} ({asset})")
            download_file(url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event, label=asset)
            if progress:
                progress(f"--- Extracting {asset} to {target_dir}")
            _extract_archive(archive, target_dir)
            archive.unlink(missing_ok=True)
    except DownloadCancelled:
        raise
    except Exception as exc:
        # If the patched Windows CUDA 13.5 NVFP4-KV bundle is unavailable, fall back cleanly to upstream b12910 CUDA 13.5.
        if backend == "cuda" and os.name == "nt" and assets and assets[0][1] == LLAMA_CPP_WIN_CUDA_NVFP4_ASSET:
            if progress:
                progress(f"WARNING: Custom NVFP4-KV CUDA 13.5 bundle unavailable ({exc}); falling back to stock llama.cpp {LLAMA_CPP_TAG} CUDA 13.5.")
            fallback_assets = llama_release_assets(backend, LLAMA_CPP_TAG, prefer_nvfp4_kv=False)
            for url, asset in fallback_assets:
                archive = bin_dir / asset
                if progress:
                    progress(f"=== Downloading llama.cpp {LLAMA_CPP_TAG} ({asset})")
                download_file(url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event, label=asset)
                if progress:
                    progress(f"--- Extracting {asset} to {target_dir}")
                _extract_archive(archive, target_dir)
                archive.unlink(missing_ok=True)
        else:
            raise

    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    found = [p for p in [target_dir / exe, *target_dir.rglob(exe)] if p.is_file()]
    if not found:
        raise RuntimeError(f"llama-server not found inside {target_dir} after extraction")
    server = found[0]
    if backend == "cuda":
        _flatten_libs_next_to_server(server, target_dir)
    if os.name != "nt":
        server.chmod(server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if progress:
        progress(f"llama-server ({backend}) ready: {server}")
    return server


def _record_provenance(models_dir: Path, key: str, art: dict, url: str) -> None:
    prov_path = models_dir / "download-provenance.json"
    data: dict = {}
    if prov_path.is_file():
        try:
            data = json.loads(prov_path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[art["local"]] = {
        "key": key,
        "repo": art["repo"],
        "revision": art["rev"],
        "remote_path": art["remote"],
        "url": url,
        "bytes": art["bytes"],
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    prov_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download_artifact(
    config: Config,
    key: str,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    art = ARTIFACTS[key]
    models_dir = config.resolved_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    url = hf_resolve_url(art["repo"], art["rev"], art["remote"])
    dest = models_dir / art["local"]
    if progress:
        progress(f"=== Checking {art['role']}: {art['local']} ({art['bytes'] / 1e9:.2f} GB)")
    download_file(
        url,
        dest,
        expected_bytes=art["bytes"],
        progress=progress,
        on_bytes=on_bytes,
        cancel_event=cancel_event,
        label=art["local"],
    )
    _record_provenance(models_dir, key, art, url)
    return dest


def provision_preset(
    config: Config,
    preset_name: str | None = None,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Install llama.cpp (matching backend) plus all GGUF files for the selected preset."""
    preset_name = preset_name or config.preset
    install_llama_cpp(config, backend=backend, progress=progress, cancel_event=cancel_event)
    for key in required_artifacts(preset_name, vision=config.vision, spec_enabled=config.spec_enabled):
        download_artifact(config, key, progress=progress, cancel_event=cancel_event)
    return check_installation(config, preset_name, backend=backend)
