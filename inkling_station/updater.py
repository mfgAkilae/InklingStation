"""Self-contained GitHub Releases auto-updater for Inkling Station -> AI Station (Windows & Linux).

Checks mfgAkilae/AIStation releases using Python stdlib only so Inkling Station users are
automatically offered AI Station as a 1-click SHA-256 verified upgrade and migrated cleanly.
Also supports legacy mfgAkilae/InklingStation release payloads as a fallback.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from . import __version__, installer
from .config import Config, data_dir

LOG = logging.getLogger("inkling-station")
AI_STATION_REPO = "mfgAkilae/AIStation"
LEGACY_REPO = "mfgAkilae/InklingStation"
REPO = AI_STATION_REPO
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases?per_page=20"
USER_AGENT = f"InklingStation/{__version__}"
CHECK_INTERVAL_SECONDS = 6 * 3600
STARTUP_CHECK_DELAY_SECONDS = 8.0
_CHUNK_BYTES = 256 * 1024
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([A-Za-z0-9]+)\.(\d+))?$")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
_ALLOWED_HOSTS = {
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_INNO_SIGNATURES: tuple[bytes, ...] = (
    b"Inno Setup Setup Data (",
    b"Inno Setup Messages (",
)
_PYI_ENV_KEYS = frozenset({
    "_MEIPASS",
    "_MEIPASS2",
    "_PYI_APPLICATION_HOME_DIR",
    "_PYI_ARCHIVE_FILE",
    "_PYI_PARENT_PROCESS_LEVEL",
    "_PYI_SPLASH_IPC",
    "TCL_LIBRARY",
    "TK_LIBRARY",
})
_HANDOFF_ENV_KEYS = frozenset({
    "IS_OLD_PID",
    "IS_OLD_PPID",
    "IS_NEW_EXE",
    "IS_NEW_APP",
    "IS_PORTABLE_EXE",
    "IS_INSTALL_MODE",
    "IS_IS_MIGRATION",
    "IS_MIGRATE_CONFIG",
    "IS_HANDOFF_SCRIPT",
    "IS_ARGS_JSON",
    "IS_HANDOFF_LOG",
})


def is_inno_setup_installer(path: Path) -> bool:
    """Return True if path contains a standard Inno Setup installer header signature."""
    try:
        overlap = max(len(sig) for sig in _INNO_SIGNATURES)
        tail = b""
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_BYTES):
                buf = tail + chunk
                if any(sig in buf for sig in _INNO_SIGNATURES):
                    return True
                tail = buf[-overlap:]
    except OSError:
        return False
    return False


def parse_version(text: str) -> tuple[int, int, int, int, int] | None:
    """Parse 1.1.12, 0.11.0, or 1.1.12-rc.1 into a sortable tuple where final > prerelease."""
    m = _VERSION_RE.match((text or "").strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m.group(4) is not None:
        return (major, minor, patch, 0, int(m.group(5)))
    return (major, minor, patch, 1, 0)


def is_newer(candidate: str, current: str = __version__) -> bool:
    cand = parse_version(candidate)
    cur = parse_version(current)
    if cand is None or cur is None:
        return False
    return cand > cur


def _validate_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    if host not in _ALLOWED_HOSTS and not host.endswith(".githubusercontent.com"):
        raise ValueError(f"Refusing untrusted update host: {host}")
    return url


def parse_sha256_file(text: str, filename: str = "") -> str:
    """Extract the 64-hex SHA256 digest from a .sha256 sidecar file."""
    fallback = ""
    base = Path(filename).name.lower() if filename else ""
    for line in (text or "").splitlines():
        m = _SHA256_RE.search(line)
        if not m:
            continue
        digest = m.group(1).lower()
        if not fallback:
            fallback = digest
        if base and base in line.lower():
            return digest
    return fallback


def expected_asset_name(
    version: str,
    platform_name: str | None = None,
    *,
    target_app: str = "AI Station",
) -> str:
    plat = platform_name or ("windows" if os.name == "nt" else "linux")
    clean = version.lstrip("v")
    prefix = "AI-Station" if target_app == "AI Station" else "Inkling-Station"
    if plat == "windows":
        return f"{prefix}-Setup-{clean}.exe"
    return f"{prefix}-{clean}-x86_64.AppImage"


def _first_summary_line(body: str) -> str:
    for raw in (body or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"[*_`]+", "", line).strip("- ").strip()
        if line:
            return line[:160]
    return ""


def pick_release(
    releases: list[dict],
    current_version: str = __version__,
    platform_name: str | None = None,
) -> dict | None:
    """Pick the newest verified AI Station release (migration upgrade), falling back to Inkling Station releases."""
    plat = platform_name or ("windows" if os.name == "nt" else "linux")

    # 1. Prefer the newest stable AI Station release (automatic migration from Inkling Station -> AI Station).
    best_ai: tuple[tuple[int, int, int, int, int], dict] | None = None
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft") or rel.get("prerelease"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        parsed = parse_version(tag)
        if parsed is None or parsed[3] == 0:
            continue
        version = tag.lstrip("v")
        wanted = expected_asset_name(version, plat, target_app="AI Station")
        wanted_sha = wanted + ".sha256"
        assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
        binary = assets.get(wanted)
        sha = assets.get(wanted_sha)
        if not binary or not sha:
            continue
        asset_url = str(binary.get("browser_download_url") or "")
        sha_url = str(sha.get("browser_download_url") or "")
        try:
            _validate_url(asset_url)
            _validate_url(sha_url)
        except ValueError:
            continue
        info = {
            "version": version,
            "tag": tag,
            "target_app": "AI Station",
            "is_migration": True,
            "title": str(rel.get("name") or f"AI Station {tag}").strip(),
            "url": str(rel.get("html_url") or f"https://github.com/{AI_STATION_REPO}/releases/tag/{tag}"),
            "published_at": str(rel.get("published_at") or ""),
            "asset_name": wanted,
            "asset_url": asset_url,
            "asset_size": int(binary.get("size") or 0),
            "sha256_url": sha_url,
            "summary": (
                "Inkling Station has evolved into AI Station — your Inkling 2 Mini models, settings, "
                "and coding agents migrate automatically (zero re-downloads)."
            ),
            "release_note": _first_summary_line(str(rel.get("body") or "")),
        }
        if best_ai is None or parsed > best_ai[0]:
            best_ai = (parsed, info)
    if best_ai is not None:
        return best_ai[1]

    # 2. Fallback: legacy InklingStation release assets.
    best_legacy: tuple[tuple[int, int, int, int, int], dict] | None = None
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft") or rel.get("prerelease"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        parsed = parse_version(tag)
        if parsed is None or parsed[3] == 0 or not is_newer(tag, current_version):
            continue
        version = tag.lstrip("v")
        wanted = expected_asset_name(version, plat, target_app="Inkling Station")
        wanted_sha = wanted + ".sha256"
        assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
        binary = assets.get(wanted)
        sha = assets.get(wanted_sha)
        if not binary or not sha:
            continue
        asset_url = str(binary.get("browser_download_url") or "")
        sha_url = str(sha.get("browser_download_url") or "")
        try:
            _validate_url(asset_url)
            _validate_url(sha_url)
        except ValueError:
            continue
        info = {
            "version": version,
            "tag": tag,
            "target_app": "Inkling Station",
            "is_migration": False,
            "title": str(rel.get("name") or tag).strip(),
            "url": str(rel.get("html_url") or f"https://github.com/{LEGACY_REPO}/releases/tag/{tag}"),
            "published_at": str(rel.get("published_at") or ""),
            "asset_name": wanted,
            "asset_url": asset_url,
            "asset_size": int(binary.get("size") or 0),
            "sha256_url": sha_url,
            "summary": _first_summary_line(str(rel.get("body") or "")),
        }
        if best_legacy is None or parsed > best_legacy[0]:
            best_legacy = (parsed, info)
    return best_legacy[1] if best_legacy is not None else None


def can_self_update() -> bool:
    """True when running from a packaged Windows .exe or Linux AppImage / installed bundle."""
    if os.name == "nt":
        return bool(getattr(sys, "frozen", False))
    return installer.installed_app_root() is not None


def updates_dir() -> Path:
    path = data_dir() / "updates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_old_updates(folder: Path | None = None) -> None:
    """Remove previously staged installers and orphaned handoff scripts."""
    root = folder or (data_dir() / "updates")
    try:
        running = Path(sys.executable).resolve()
    except OSError:
        running = None
    if root.is_dir():
        for item in root.iterdir():
            if not item.is_file():
                continue
            try:
                if running is not None and item.resolve() == running:
                    continue
                item.unlink(missing_ok=True)
            except OSError:
                continue
    parent = root.parent if folder is not None else data_dir()
    if parent.is_dir():
        for script in parent.glob("update-handoff*.ps1"):
            try:
                script.unlink(missing_ok=True)
            except OSError:
                continue


def _http_open(url: str, headers: dict[str, str] | None = None, timeout: int = 30):
    _validate_url(url)
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, headers=hdrs)
    resp = urllib.request.urlopen(req, timeout=timeout)
    try:
        final_url = resp.geturl()
        if final_url:
            _validate_url(final_url)
    except Exception:
        resp.close()
        raise
    return resp


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _powershell_exe() -> str:
    found = shutil.which("powershell.exe")
    if found:
        return found
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    cand = os.path.join(sysroot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return cand if os.path.isfile(cand) else "powershell.exe"


def _win_process_image_path(pid: int) -> str | None:
    if os.name != "nt" or pid <= 0:
        return None
    try:
        import ctypes.wintypes as wt

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.OpenProcess.restype = wt.HANDLE
        k32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
        k32.QueryFullProcessImageNameW.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        handle = k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            size = wt.DWORD(32768)
            buf = ctypes.create_unicode_buffer(size.value)
            if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return None
            return buf.value
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return None


def parent_bootloader_pid() -> int | None:
    """Return the PyInstaller --onefile parent bootloader PID on Windows if it wraps this process."""
    if os.name != "nt" or not getattr(sys, "frozen", False) or not getattr(sys, "_MEIPASS", None):
        return None
    ppid = os.getppid()
    if ppid <= 0 or ppid == os.getpid():
        return None
    parent_img = _win_process_image_path(ppid)
    if not parent_img:
        return None
    try:
        same = os.path.normcase(os.path.realpath(parent_img)) == os.path.normcase(os.path.realpath(sys.executable))
    except OSError:
        same = False
    return ppid if same else None


def clean_handoff_env(base_env: dict[str, str] | None = None, *, is_windows: bool | None = None) -> dict[str, str]:
    """Strip PyInstaller / AppImage / stale handoff variables before spawning the new binary."""
    win = (os.name == "nt") if is_windows is None else is_windows
    raw = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    image_vars = set(installer.IMAGE_VARIABLES)
    for k, v in raw.items():
        ku = k.upper() if win else k
        if (
            k in _PYI_ENV_KEYS
            or ku in _PYI_ENV_KEYS
            or k in _HANDOFF_ENV_KEYS
            or ku in _HANDOFF_ENV_KEYS
            or ku.startswith("_PYI_")
            or ku.startswith("_MEIPASS")
            or ku.startswith("PYINSTALLER_")
        ):
            continue
        if not win and k in image_vars:
            continue
        cleaned[k] = v

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        try:
            mei_norm = os.path.normcase(os.path.normpath(str(meipass)))
        except OSError:
            mei_norm = str(meipass)
        for path_key in list(cleaned.keys()):
            if (path_key.upper() == "PATH") if win else (path_key == "PATH"):
                parts = cleaned[path_key].split(os.pathsep)
                kept = [p for p in parts if p and os.path.normcase(os.path.normpath(p)) != mei_norm]
                cleaned[path_key] = os.pathsep.join(kept)
    return cleaned


_WIN_HANDOFF_PS = r"""
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Continue'
$oldPid = 0
if ($env:IS_OLD_PID) { [void][int]::TryParse($env:IS_OLD_PID, [ref]$oldPid) }
$oldPpid = 0
if ($env:IS_OLD_PPID) { [void][int]::TryParse($env:IS_OLD_PPID, [ref]$oldPpid) }
$newExe = $env:IS_NEW_EXE
$portable = $env:IS_PORTABLE_EXE
$installMode = if ($env:IS_INSTALL_MODE) { $env:IS_INSTALL_MODE } else { 'replace' }
$isMigration = ($env:IS_IS_MIGRATION -eq '1')
$migrateConfig = $env:IS_MIGRATE_CONFIG
$scriptSelf = $env:IS_HANDOFF_SCRIPT
$argsJson = $env:IS_ARGS_JSON
$logPath = $env:IS_HANDOFF_LOG

function Write-Log([string]$msg) {
  if (-not $logPath) { return }
  try {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff') $msg"
    Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
  } catch {}
}

if ($logPath) {
  try {
    $logDir = Split-Path -Parent $logPath
    if ($logDir -and -not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
    Set-Content -LiteralPath $logPath -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff') InklingStation handoff started (mode=$installMode, migration=$isMigration, oldPid=$oldPid, oldPpid=$oldPpid)" -Encoding UTF8 -ErrorAction SilentlyContinue
  } catch {}
}

function Quote-WinArg([string]$s) {
  if ($null -eq $s -or $s.Length -eq 0) { return '""' }
  if ($s -notmatch '[\s"]') { return $s }
  $escaped = $s -replace '(\\*)"', '$1$1\"'
  $escaped = $escaped -replace '(\\+)$', '$1$1'
  return '"' + $escaped + '"'
}

try {
  $argList = @()
  if ($argsJson) {
    $parsed = $argsJson | ConvertFrom-Json
    if ($parsed -is [System.Array]) { $argList = @($parsed) } elseif ($parsed) { $argList = @([string]$parsed) }
  }

  $deadline = (Get-Date).AddSeconds(90)
  while ((Get-Date) -lt $deadline) {
    $childAlive = ($oldPid -gt 0) -and [bool](Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
    $parentAlive = ($oldPpid -gt 0 -and $oldPpid -ne $oldPid) -and [bool](Get-Process -Id $oldPpid -ErrorAction SilentlyContinue)
    if (-not $childAlive -and -not $parentAlive) { break }
    Start-Sleep -Milliseconds 250
  }
  Start-Sleep -Milliseconds 350

  $target = $newExe
  if ($installMode -eq 'inno') {
    $setupArgs = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-')
    if ($isMigration) {
      $setupArgs += '/AISMIGFROM=inkling-station'
      if ($portable) {
        $destDir = Join-Path (Split-Path -Parent $portable) 'AI-Station'
        $setupArgs += ("/DIR=" + $destDir)
        $setupArgs += @('/NOICONS', '/AISPORTABLE=1')
        $destExe = Join-Path $destDir 'AI-Station.exe'
      } else {
        $destDir = Join-Path $env:LOCALAPPDATA 'Programs\AI Station'
        $setupArgs += ("/DIR=" + $destDir)
        $destExe = Join-Path $destDir 'AI-Station.exe'
      }
    } elseif ($portable) {
      $destDir = Split-Path -Parent $portable
      $setupArgs += ("/DIR=" + $destDir)
      $setupArgs += @('/NOICONS', '/AISPORTABLE=1')
      $destExe = $portable
    } else {
      $destExe = Join-Path $env:LOCALAPPDATA 'Programs\AI Station\AI-Station.exe'
    }
    $setupJoined = ($setupArgs | ForEach-Object { Quote-WinArg ([string]$_) }) -join ' '
    Write-Log "Running Inno Setup installer $newExe ($setupJoined)"
    $setupProc = Start-Process -FilePath $newExe -ArgumentList $setupJoined -Wait -PassThru
    $setupCode = if ($null -ne $setupProc) { $setupProc.ExitCode } else { -1 }
    Write-Log "Inno Setup finished (exit=$setupCode)"
    if ($setupCode -ne 0) { throw "Inno Setup installer exited with code $setupCode" }
    if (-not (Test-Path -LiteralPath $destExe)) { throw "Installed executable not found: $destExe" }
    $target = $destExe
  } elseif ($portable -and -not $isMigration) {
    for ($i = 0; $i -lt 30; $i++) {
      try {
        Move-Item -LiteralPath $newExe -Destination $portable -Force
        $target = $portable
        break
      } catch { Start-Sleep -Milliseconds 250 }
    }
  }

  foreach ($varName in @('IS_OLD_PID','IS_OLD_PPID','IS_NEW_EXE','IS_PORTABLE_EXE','IS_INSTALL_MODE','IS_IS_MIGRATION','IS_MIGRATE_CONFIG','IS_HANDOFF_SCRIPT','IS_ARGS_JSON','IS_HANDOFF_LOG')) {
    Remove-Item -Path ("Env:" + $varName) -ErrorAction SilentlyContinue
  }
  Get-ChildItem Env: | Where-Object { $_.Name -like '_PYI_*' -or $_.Name -like '_MEIPASS*' -or $_.Name -like 'PYINSTALLER_*' } | ForEach-Object {
    Remove-Item -Path ("Env:" + $_.Name) -ErrorAction SilentlyContinue
  }
  if ($isMigration) {
    $env:AIS_MIGRATE_FROM = 'inkling-station'
    if ($migrateConfig) { $env:AIS_MIGRATE_CONFIG = $migrateConfig }
  }

  $workDir = Split-Path -Parent $target
  Write-Log "Launching $target (cwd=$workDir, args=$($argList.Count))"
  if ($argList.Count -gt 0) {
    $joined = ($argList | ForEach-Object { Quote-WinArg ([string]$_) }) -join ' '
    Start-Process -FilePath $target -ArgumentList $joined -WorkingDirectory $workDir | Out-Null
  } else {
    Start-Process -FilePath $target -WorkingDirectory $workDir | Out-Null
  }
} catch {
  Write-Log ("FATAL: " + $_.Exception.Message)
  exit 1
} finally {
  if ($scriptSelf) { Remove-Item -LiteralPath $scriptSelf -Force -ErrorAction SilentlyContinue }
}
"""

_LINUX_HANDOFF_SH = """
i=0
while [ -n "$IS_OLD_PID" ] && kill -0 "$IS_OLD_PID" 2>/dev/null && [ "$i" -lt 450 ]; do
  sleep 0.2
  i=$((i + 1))
done
sleep 0.3
NEW_APP="$IS_NEW_APP"
unset IS_OLD_PID IS_NEW_APP
exec "$NEW_APP" "$@"
"""


def spawn_handoff(
    staged_path: Path,
    old_pid: int,
    relaunch_args: list[str] | None = None,
    portable_target: Path | None = None,
    *,
    is_migration: bool = True,
    migrate_config: Path | None = None,
    old_parent_pid: int | None = None,
    handoff_log: Path | None = None,
) -> subprocess.Popen:
    """Launch a detached helper that waits for old_pid to exit, then installs & starts AI Station."""
    args = list(relaunch_args or [])
    if is_migration and "--migrate-from" not in args:
        args.extend(["--migrate-from", "inkling-station"])
        if migrate_config is not None:
            args.extend(["--migrate-config", str(migrate_config)])

    if os.name == "nt":
        mode = "inno" if is_inno_setup_installer(staged_path) else "replace"
        log_path = handoff_log or (data_dir() / "update-handoff.log")
        script_dir = log_path.parent
        script_dir.mkdir(parents=True, exist_ok=True)
        script_path = script_dir / f"update-handoff-{os.getpid()}.ps1"
        script_path.write_text(_WIN_HANDOFF_PS, encoding="utf-8", newline="\r\n")
        env = clean_handoff_env(is_windows=True)
        env.update({
            "IS_OLD_PID": str(old_pid),
            "IS_OLD_PPID": str(old_parent_pid) if old_parent_pid else "",
            "IS_NEW_EXE": str(staged_path),
            "IS_PORTABLE_EXE": str(portable_target) if portable_target else "",
            "IS_INSTALL_MODE": mode,
            "IS_IS_MIGRATION": "1" if is_migration else "0",
            "IS_MIGRATE_CONFIG": str(migrate_config) if migrate_config else "",
            "IS_HANDOFF_SCRIPT": str(script_path),
            "IS_ARGS_JSON": json.dumps(args) if args else "",
            "IS_HANDOFF_LOG": str(log_path),
        })
        # Never combine DETACHED_PROCESS with PowerShell 5.1 (it exits 0 without running scripts).
        return subprocess.Popen(
            [
                _powershell_exe(),
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "RemoteSigned",
                "-File",
                str(script_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW | NEW_PROCESS_GROUP,
            close_fds=True,
            env=env,
        )

    staged_path.chmod(0o755)
    env = clean_handoff_env(is_windows=False)
    env.update({
        "IS_OLD_PID": str(old_pid),
        "IS_NEW_APP": str(staged_path),
    })
    if is_migration:
        env["AIS_MIGRATE_FROM"] = "inkling-station"
        if migrate_config is not None:
            env["AIS_MIGRATE_CONFIG"] = str(migrate_config)
    if not os.path.exists("/dev/fuse") or not os.access("/dev/fuse", os.R_OK | os.W_OK):
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    return subprocess.Popen(
        ["/bin/sh", "-c", _LINUX_HANDOFF_SH, "inkling-station-update", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
        env=env,
    )


class Updater:
    """Thread-safe release checker and verified 1-click upgrade to AI Station."""

    def __init__(
        self,
        config: Config,
        log,
        current_version: str = __version__,
        api_url: str = RELEASES_API,
        allow_self_update: bool | None = None,
    ) -> None:
        self.config = config
        self.log = log
        self.current_version = current_version
        self.api_url = api_url
        self.allow_self_update = can_self_update() if allow_self_update is None else allow_self_update
        self.status = "idle"
        self.release: dict | None = None
        self.dismissed_version = ""
        self.progress: list[int] | None = None
        self.checked_at: float | None = None
        self.error = ""
        self._cancelled = False
        self._lock = threading.Lock()
        self._mock_release: dict | None = None

    def snapshot(self) -> dict:
        with self._lock:
            rel = dict(self.release) if self.release else None
            return {
                "current": self.current_version,
                "status": self.status,
                "available": rel,
                "dismissed": bool(rel and self.dismissed_version == rel["version"]),
                "can_self_update": self.allow_self_update,
                "progress": list(self.progress) if self.progress else None,
                "checked_at": self.checked_at,
                "error": self.error,
                "enabled": self.config.check_updates,
            }

    def dismiss(self) -> None:
        with self._lock:
            if self.release:
                self.dismissed_version = self.release["version"]
            if self.status == "error":
                self.status = "available" if self.release else "idle"
                self.error = ""

    def cancel(self) -> None:
        with self._lock:
            if self.status in ("downloading", "verifying"):
                self._cancelled = True

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def check_async(self, manual: bool = False) -> bool:
        with self._lock:
            if self.status in ("checking", "downloading", "verifying", "restarting"):
                return False
            self.status = "checking"
            if manual:
                self.error = ""
                self.dismissed_version = ""
        threading.Thread(target=self.check_sync, kwargs={"manual": manual}, name="update-check", daemon=True).start()
        return True

    def check_sync(self, manual: bool = False) -> dict:
        try:
            if self.config.mock:
                rel = dict(self._mock_release) if self._mock_release else None
            else:
                with _http_open(self.api_url, {"Accept": "application/vnd.github+json"}, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8", "replace"))
                if not isinstance(payload, list):
                    raise ValueError("Unexpected GitHub releases response")
                rel = pick_release(payload, current_version=self.current_version)
            with self._lock:
                self.checked_at = round(time.time(), 1)
                self.error = ""
                if rel is not None:
                    self.release = rel
                    self.status = "available"
                else:
                    self.release = None
                    self.status = "up_to_date"
            if rel is not None:
                target_name = rel.get("target_app") or "AI Station"
                self.log.add(f"--- Upgrade available: {target_name} v{rel['version']} ({rel['url']})", "step")
        except Exception as exc:
            LOG.info("update check failed: %s", exc)
            with self._lock:
                self.checked_at = round(time.time(), 1)
                if manual:
                    self.error = f"Could not check GitHub for updates: {exc}"
                    self.status = "error"
                else:
                    self.status = "available" if self.release else "idle"
        return self.snapshot()

    def start_install(self, on_ready: Callable[[Path], None]) -> dict:
        with self._lock:
            if self.status in ("downloading", "verifying", "restarting"):
                return {"ok": False, "error": "An update is already in progress."}
            if not self.release:
                return {"ok": False, "error": "No update is available yet. Check for updates first."}
            if not self.allow_self_update and not self.config.mock:
                return {"ok": False, "error": "Self-update is only available in packaged releases. Download from GitHub."}
            rel = dict(self.release)
            self.status = "downloading"
            self.error = ""
            self.progress = [0, int(rel.get("asset_size") or 0)]
            self._cancelled = False
        threading.Thread(target=self._run_install, args=(rel, on_ready), name="update-install", daemon=True).start()
        return {"ok": True, "version": rel["version"], "target_app": rel.get("target_app", "AI Station")}

    def _run_install(self, rel: dict, on_ready: Callable[[Path], None]) -> None:
        try:
            target_name = rel.get("target_app") or "AI Station"
            self.log.add(f"--- Downloading {target_name} v{rel['version']} ({rel['asset_name']})...", "step")
            if self.config.mock:
                total = int(rel.get("asset_size") or 15_000_000)
                for frac in (0.35, 0.75, 1.0):
                    if self._is_cancelled():
                        raise InterruptedError("Update cancelled")
                    with self._lock:
                        self.progress = [int(total * frac), total]
                    time.sleep(0.15)
                with self._lock:
                    self.status = "restarting"
                on_ready(updates_dir() / rel["asset_name"])
                return

            with _http_open(rel["sha256_url"], timeout=30) as resp:
                sha_text = resp.read().decode("utf-8", "replace")
            expected_sha = parse_sha256_file(sha_text, rel["asset_name"])
            if not expected_sha:
                raise RuntimeError(f"Release checksum file {rel['asset_name']}.sha256 did not contain a valid SHA-256.")

            dest = updates_dir() / rel["asset_name"]
            if dest.is_file() and _sha256_file(dest) == expected_sha:
                size = dest.stat().st_size
                with self._lock:
                    self.progress = [size, size]
            else:
                part = dest.with_name(dest.name + ".part")
                part.unlink(missing_ok=True)
                with _http_open(rel["asset_url"], timeout=120) as resp, part.open("wb") as out:
                    total = int(resp.headers.get("Content-Length") or rel.get("asset_size") or 0)
                    done = 0
                    last = 0.0
                    while True:
                        if self._is_cancelled():
                            raise InterruptedError("Update cancelled")
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last >= 0.25 or (total and done >= total):
                            last = now
                            with self._lock:
                                self.progress = [done, max(total, done)]
                with self._lock:
                    self.status = "verifying"
                actual_sha = _sha256_file(part)
                if actual_sha != expected_sha:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 verification failed for {rel['asset_name']}: "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )
                os.replace(part, dest)

            self.log.add(f"--- {target_name} v{rel['version']} verified (SHA-256 OK). Launching migration...", "step")
            with self._lock:
                self.status = "restarting"
            on_ready(dest)
        except InterruptedError:
            self.log.add("Update download cancelled.", "warn")
            with self._lock:
                self.status = "available"
                self.progress = None
                self.error = ""
        except Exception as exc:
            self.log.add(f"Update failed: {exc}", "error")
            with self._lock:
                self.status = "error"
                self.progress = None
                self.error = str(exc)
