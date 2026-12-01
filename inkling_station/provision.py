"""Idempotenter Downloader & Provisioner fuer llama.cpp (b12905+) und Inkling-2-Mini-GGUFs.

Reine Python-Standardbibliothek, resumable Downloads per HTTP Range, Groessenpruefung,
Cancel-Support und Provenance-Protokoll (download-provenance.json).

Wichtig fuer Mainline llama.cpp:
- Target- und DSpark-Dateien aus unsloth/Inkling-2-Mini-GGUF werden gezielt aus
  `Mainline_Support/*.gguf_file` geladen und lokal als `.gguf` gespeichert.
- DFlash2-Drafter kommen aus `maternion/Inkling-2-Mini-DFlash2-GGUF` (mit `token_embd_norm.weight`
  und realem 200.058-Vocab).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .config import (
    ARTIFACTS,
    LLAMA_CPP_LINUX_VULKAN_ASSET,
    LLAMA_CPP_TAG,
    LLAMA_CPP_WIN_VULKAN_ASSET,
    PRESETS,
    Config,
)

USER_AGENT = "inkling-station/0.1.0"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


class DownloadCancelled(Exception):
    """Wird ausgeloest, wenn der Nutzer das Setup waehrend eines Downloads abbricht."""


def hf_resolve_url(repo: str, rev: str, remote_path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{remote_path}?download=true"


def llama_release_url(tag: str = LLAMA_CPP_TAG) -> tuple[str, str]:
    asset = LLAMA_CPP_WIN_VULKAN_ASSET if os.name == "nt" else LLAMA_CPP_LINUX_VULKAN_ASSET
    return f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset}", asset


def find_llama_server(config: Config) -> Path | None:
    """Sucht llama-server: 1) expliziter Pfad, 2) <work_dir>/bin/, 3) PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if config.llama_server_bin:
        p = Path(config.llama_server_bin)
        return p if p.is_file() else None
    bin_dir = config.resolved_bin_dir()
    for candidate in (
        bin_dir / exe,
        bin_dir / "build" / "bin" / exe,
        bin_dir / LLAMA_CPP_TAG / exe,
    ):
        if candidate.is_file():
            return candidate
    if bin_dir.is_dir():
        for found in bin_dir.rglob(exe):
            if found.is_file():
                return found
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


def check_installation(config: Config, preset_name: str | None = None) -> dict:
    preset_name = preset_name or config.preset
    server = find_llama_server(config)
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
    """Laedt eine Datei resumable herunter und verschiebt sie atomar an ihr Ziel."""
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


def install_llama_cpp(
    config: Config,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Laedt das gepinnte llama.cpp Vulkan-Release (b12905) herunter und entpackt es."""
    existing = find_llama_server(config)
    if existing is not None:
        if progress:
            progress(f"llama-server already present: {existing}")
        return existing

    url, asset = llama_release_url(LLAMA_CPP_TAG)
    bin_dir = config.resolved_bin_dir()
    archive = bin_dir / asset
    if progress:
        progress(f"=== Downloading llama.cpp {LLAMA_CPP_TAG} ({asset})")
    download_file(url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event, label=asset)

    target_dir = bin_dir / LLAMA_CPP_TAG
    target_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"--- Extracting {asset} to {target_dir}")
    if asset.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(target_dir)
    archive.unlink(missing_ok=True)

    server = find_llama_server(config)
    if server is None:
        raise RuntimeError(f"llama-server not found inside {target_dir} after extraction")
    if os.name != "nt":
        server.chmod(server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if progress:
        progress(f"llama-server ready: {server}")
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
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Installiert llama.cpp (falls fehlend) + alle GGUFs des gewaehlten Presets."""
    preset_name = preset_name or config.preset
    install_llama_cpp(config, progress=progress, cancel_event=cancel_event)
    for key in required_artifacts(preset_name, vision=config.vision, spec_enabled=config.spec_enabled):
        download_artifact(config, key, progress=progress, cancel_event=cancel_event)
    return check_installation(config, preset_name)
