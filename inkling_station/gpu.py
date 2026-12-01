"""GPU monitoring for NVIDIA (RTX 5090 etc. via nvidia-smi) and AMD Radeon (RX 6800 XT via WDDM/sysfs).

Windows:
- NVIDIA cards are read directly from `nvidia-smi` (exact VRAM, utilization, power, temperature, PCI index).
- AMD cards (without nvidia-smi) read 64-bit dedicated VRAM from `HardwareInformation.qwMemorySize`
  (avoiding the 4 GiB 32-bit overflow of Win32_VideoController.AdapterRAM) plus native WDDM counters.

Linux:
- Combines `nvidia-smi` (when installed) and `/sys/class/drm/card*/device/` (`amdgpu` sysfs).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_WIN_GPU_QUERY = r"""
$ErrorActionPreference = 'SilentlyContinue'
$adapters = @()
$regBase = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$regItems = Get-ChildItem -Path $regBase | Where-Object { $_.PSChildName -match '^\d{4}$' }
$regByDesc = @{}
foreach ($item in $regItems) {
  $p = Get-ItemProperty -Path $item.PSPath
  $desc = $p.DriverDesc
  $qw = $p.'HardwareInformation.qwMemorySize'
  if ($desc -and $qw) {
    $bytes = if ($qw -is [byte[]]) { [BitConverter]::ToUInt64($qw, 0) } else { [uint64]$qw }
    if ($bytes -gt 0) { $regByDesc[$desc] = [math]::Round($bytes / 1MB) }
  }
}

$memCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory)
$engCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine)

$memByLuid = @{}
foreach ($m in $memCounters) {
  if ($m.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)') {
    $luid = $Matches[1].ToLower()
    $used = [math]::Round(($m.DedicatedUsage) / 1MB)
    $shared = [math]::Round(($m.SharedUsage) / 1MB)
    if (-not $memByLuid.ContainsKey($luid) -or $used -gt $memByLuid[$luid].used) {
      $memByLuid[$luid] = @{ used = $used; shared = $shared }
    }
  }
}

$utilByLuid = @{}
foreach ($e in $engCounters) {
  if ($e.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)' -and $e.Name -match 'engtype_(3D|Compute|Copy)') {
    $luid = $Matches[1].ToLower()
    $v = [double]$e.UtilizationPercentage
    if (-not $utilByLuid.ContainsKey($luid) -or $v -gt $utilByLuid[$luid]) {
      $utilByLuid[$luid] = $v
    }
  }
}

$controllers = @(Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -notmatch 'Virtual|Basic Display' })
$luids = @($memByLuid.Keys | Sort-Object { -$memByLuid[$_].used })
$idx = 0
foreach ($vc in $controllers) {
  $total = if ($regByDesc.ContainsKey($vc.Name)) { $regByDesc[$vc.Name] } elseif ($vc.AdapterRAM) { [math]::Round([uint64]$vc.AdapterRAM / 1MB) } else { 0 }
  $adapters += [pscustomobject]@{
    index = $idx
    name = $vc.Name
    mem_total = $total
    driver = $vc.DriverVersion
  }
  $idx++
}

$counterRows = foreach ($k in $luids) {
  [pscustomobject]@{
    luid = $k
    mem_used = $memByLuid[$k].used
    mem_shared = $memByLuid[$k].shared
    util = if ($utilByLuid.ContainsKey($k)) { [math]::Round($utilByLuid[$k], 1) } else { 0.0 }
  }
}

[pscustomobject]@{
  adapters = @($adapters)
  counters = @($counterRows)
} | ConvertTo-Json -Depth 4 -Compress
"""

_PROCESS_QUERY = r"""
$ErrorActionPreference = 'SilentlyContinue'
$rows = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
  Where-Object { $_.DedicatedUsage -gt 150MB } | Sort-Object DedicatedUsage -Descending | Select-Object -First 8
$out = foreach ($row in $rows) {
  $id = if ($row.Name -match 'pid_(\d+)_') { [int]$Matches[1] } else { 0 }
  $proc = if ($id) { Get-Process -Id $id -ErrorAction SilentlyContinue } else { $null }
  [pscustomobject]@{ pid = $id; name = $(if ($proc) { $proc.ProcessName } else { 'unknown' }); mib = [math]::Round($row.DedicatedUsage / 1MB) }
}
ConvertTo-Json -Compress -InputObject @($out)
"""

_NV_FIELDS = (
    "index", "name", "utilization.gpu", "memory.used", "memory.total",
    "memory.free", "power.draw", "power.limit", "temperature.gpu", "fan.speed",
)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def parse_nvidia_line(line: str) -> dict | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != len(_NV_FIELDS):
        return None
    index = _number(parts[0])
    if index is None:
        return None
    return {
        "index": int(index),
        "name": parts[1],
        "vendor": "nvidia",
        "util": _number(parts[2]),
        "mem_used": _number(parts[3]),
        "mem_total": _number(parts[4]),
        "mem_free": _number(parts[5]),
        "power": _number(parts[6]),
        "power_limit": _number(parts[7]),
        "temp": _number(parts[8]),
        "fan": _number(parts[9]),
        "source": "nvidia-smi",
    }


def _query_nvidia(timeout: float = 5.0) -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(_NV_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    return [row for row in (parse_nvidia_line(line) for line in result.stdout.splitlines()) if row]


def _guess_vendor(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "intel" in low or "arc" in low:
        return "intel"
    return "unknown"


def parse_windows_payload(payload: dict) -> list[dict]:
    """Merge 64-bit registry adapter VRAM sizes with live WDDM performance counters."""
    adapters = payload.get("adapters") or []
    counters = payload.get("counters") or []
    if isinstance(adapters, dict):
        adapters = [adapters]
    if isinstance(counters, dict):
        counters = [counters]

    used_counters = list(counters)
    rows: list[dict] = []
    for idx, adapter in enumerate(adapters):
        if not isinstance(adapter, dict) or not adapter.get("name"):
            continue
        mem_total = _number(adapter.get("mem_total")) or 0.0
        chosen = None
        for c in used_counters:
            used = _number(c.get("mem_used")) or 0.0
            if mem_total <= 0 or used <= mem_total * 1.05:
                chosen = c
                break
        if chosen is not None:
            used_counters.remove(chosen)
        mem_used = _number(chosen.get("mem_used")) if chosen else None
        mem_free = max(0.0, mem_total - mem_used) if (mem_total > 0 and mem_used is not None) else None
        name = str(adapter["name"])
        rows.append({
            "index": int(adapter.get("index", idx)),
            "name": name,
            "vendor": _guess_vendor(name),
            "util": _number(chosen.get("util")) if chosen else None,
            "mem_used": mem_used,
            "mem_total": mem_total if mem_total > 0 else None,
            "mem_free": mem_free,
            "mem_shared": _number(chosen.get("mem_shared")) if chosen else None,
            "power": None,
            "power_limit": None,
            "temp": None,
            "fan": None,
            "driver": adapter.get("driver"),
            "source": "windows-wddm",
        })
    return rows


def _query_windows(timeout: float = 12.0) -> list[dict]:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _WIN_GPU_QUERY],
        capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"powershell exit {result.returncode}")
    text = result.stdout.strip()
    if not text:
        return []
    return parse_windows_payload(json.loads(text))


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def query_linux_sysfs(drm_root: Path = Path("/sys/class/drm")) -> list[dict]:
    """Read AMD GPUs directly from amdgpu sysfs (no rocm-smi required)."""
    if not drm_root.is_dir():
        return []
    rows: list[dict] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vram_total_s = _read_text(dev / "mem_info_vram_total")
        vram_used_s = _read_text(dev / "mem_info_vram_used")
        if vram_total_s is None or vram_used_s is None:
            continue
        vendor_id = (_read_text(dev / "vendor") or "").lower()
        product = _read_text(dev / "product_name")
        if not product:
            device_id = (_read_text(dev / "device") or "").lower()
            product = "AMD Radeon RX 6800 XT" if device_id == "0x73bf" else f"AMD GPU ({device_id or card.name})"
            if vendor_id != "0x1002":
                product = f"GPU {card.name} ({vendor_id}:{device_id})"
        mem_total = round(int(vram_total_s) / (1024 * 1024), 1)
        mem_used = round(int(vram_used_s) / (1024 * 1024), 1)
        util = _number(_read_text(dev / "gpu_busy_percent"))
        temp = power = power_limit = None
        hwmon_dir = dev / "hwmon"
        if hwmon_dir.is_dir():
            for hm in sorted(hwmon_dir.glob("hwmon*")):
                t_raw = _read_text(hm / "temp1_input")
                if t_raw and temp is None:
                    temp = round(int(t_raw) / 1000.0, 1)
                p_raw = _read_text(hm / "power1_average") or _read_text(hm / "power1_input")
                if p_raw and power is None:
                    power = round(int(p_raw) / 1_000_000.0, 1)
                pl_raw = _read_text(hm / "power1_cap")
                if pl_raw and power_limit is None:
                    power_limit = round(int(pl_raw) / 1_000_000.0, 1)
        idx = int(card.name.replace("card", "")) if card.name.replace("card", "").isdigit() else len(rows)
        rows.append({
            "index": idx,
            "name": product,
            "vendor": "amd" if vendor_id == "0x1002" else _guess_vendor(product),
            "util": util,
            "mem_used": mem_used,
            "mem_total": mem_total,
            "mem_free": round(max(0.0, mem_total - mem_used), 1),
            "power": power,
            "power_limit": power_limit,
            "temp": temp,
            "fan": None,
            "source": "amdgpu-sysfs",
        })
    return rows


def query_once(match: str = "", timeout: float = 12.0) -> list[dict]:
    """Query all available NVIDIA and AMD GPUs (preferring exact nvidia-smi readings for NVIDIA)."""
    if os.name == "nt":
        nv_rows = _query_nvidia(timeout=min(timeout, 5.0))
        if match and any(match.lower() in r["name"].lower() for r in nv_rows):
            return nv_rows
        if nv_rows and not (match and any(k in match.lower() for k in ("amd", "radeon", "6800", "7900", "9070"))):
            return nv_rows
        try:
            win_rows = _query_windows(timeout=timeout)
        except Exception:
            win_rows = []
        nv_by_name = {r["name"].lower(): r for r in nv_rows}
        rows: list[dict] = []
        for row in win_rows:
            nv = nv_by_name.get(row["name"].lower())
            rows.append(nv if nv else row)
        if not rows and nv_rows:
            rows = nv_rows
        return rows

    nv_rows = _query_nvidia(timeout=min(timeout, 5.0))
    sysfs_rows = query_linux_sysfs()
    return nv_rows + sysfs_rows


def _is_discrete(row: dict) -> bool:
    name = (row.get("name") or "").lower()
    if row.get("vendor") == "nvidia":
        return True
    if any(tag in name for tag in ("radeon rx", "radeon pro", "instinct", "arc a", "arc b")):
        return True
    return False


def pick(rows: list[dict], match: str = "") -> dict | None:
    if not rows:
        return None
    if match:
        for row in rows:
            if match.lower() in row["name"].lower():
                return row
    discrete = [r for r in rows if _is_discrete(r)]
    pool = discrete if discrete else rows
    return max(pool, key=lambda r: r.get("mem_total") or 0)


def short_name(card: dict | None) -> str:
    if not card or not card.get("name"):
        return "GPU"
    return (
        card["name"]
        .replace("NVIDIA GeForce ", "")
        .replace("AMD Radeon ", "Radeon ")
        .strip()
    )


def gpu_processes(timeout: float = 15.0, max_mib: float = 0.0) -> list[dict]:
    """Dedicated GPU VRAM per Windows process (all adapters)."""
    if os.name != "nt":
        return []
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _PROCESS_QUERY],
            capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
        )
        rows = json.loads(result.stdout.strip() or "[]")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return []
    if isinstance(rows, dict):
        rows = [rows]
    best: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("mib") or row.get("name") in ("dwm", "csrss"):
            continue
        if max_mib and row["mib"] > max_mib:
            continue
        if row["pid"] not in best or row["mib"] > best[row["pid"]]["mib"]:
            best[row["pid"]] = row
    return sorted(best.values(), key=lambda r: -r["mib"])


class GpuMonitor:
    """Background poller for the selected GPU (NVIDIA or AMD)."""

    def __init__(self, match: str = "", interval: float = 1.5) -> None:
        self.match = match
        self.interval = interval
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            try:
                rows = query_once(self.match, timeout=8.0)
                self.all_gpus = rows
                chosen = pick(rows, self.match)
                if chosen is not None:
                    chosen["t"] = round(time.time(), 3)
                    self.latest = chosen
                    self.error = None
                else:
                    self.error = f"No GPU found (filter: '{self.match}')" if self.match else "No GPU detected"
            except Exception as exc:
                self.error = f"GPU query failed: {exc}"
            wait = max(0.2, self.interval - (time.time() - started))
            self._stop.wait(wait)
