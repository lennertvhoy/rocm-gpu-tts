"""Admission guard: keep the GPU model off the card while another heavy workload needs GPU or RAM.

Rules:
  * a manual hold file (<CONFIG_DIR>/disabled) wins
  * an optional external busy-check command (guard.busy_command or ROCM_GPU_TTS_BUSY_CMD)
    can pause/unload the daemon when a competing GPU workload is active
  * starting needs at least guard.min_available_gib of free RAM and guard.min_free_vram_gib of free VRAM
Live speech keeps working through the Edge/Piper fallback whenever the guard blocks the GPU. Stdlib only.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from . import config

_cache: dict = {"t": 0.0, "v": None}


def hold_file() -> Path:
    return config.CONFIG_DIR / "disabled"


def busy_hook_active(cfg: Optional[dict] = None) -> Optional[bool]:
    """Run the optional external busy-check hook, if configured.

    Contract:
      * If stdout is a JSON object containing ``{"busy": true}`` or ``{"busy": false}``,
        return that boolean.
      * Otherwise, a non-zero exit status means busy and exit status 0 means idle.
      * If no command is configured or the executable is missing, return None.
    """
    cfg = cfg or config.load()
    raw = os.environ.get("ROCM_GPU_TTS_BUSY_CMD")
    if raw is None:
        raw = str(cfg.get("guard", {}).get("busy_command", "") or "")
    raw = raw.strip()
    if not raw:
        return None
    parts = shlex.split(raw)
    if not parts:
        return None
    exe = shutil.which(parts[0])
    if not exe:
        return None
    try:
        r = subprocess.run([exe, *parts[1:]], capture_output=True, text=True, timeout=4)
    except Exception:
        return None
    stdout = (r.stdout or "").strip()
    if stdout.startswith("{"):
        try:
            d = json.loads(stdout)
            if isinstance(d, dict) and "busy" in d:
                return bool(d["busy"])
        except json.JSONDecodeError:
            pass
    return r.returncode != 0


def mem_available_gib() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1048576.0
    except OSError:
        pass
    return 99.0


def vram_free_gib() -> Optional[float]:
    """Free VRAM on the discrete GPU (largest card), from Linux DRM sysfs; None when unavailable."""
    best = None
    for dev in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            total = int((dev / "mem_info_vram_total").read_text())
            used = int((dev / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        if best is None or total > best[0]:
            best = (total, used)
    return None if best is None else (best[0] - best[1]) / 1073741824.0


def check(cfg: Optional[dict] = None, *, starting: bool = True, use_cache: bool = False) -> tuple[bool, str]:
    """Return (allowed, reason). `starting` also applies the free-RAM/VRAM admission thresholds."""
    cfg = cfg or config.load()
    g = cfg.get("guard", {})
    now = time.time()
    if use_cache and _cache["v"] is not None and now - _cache["t"] < 20:
        return _cache["v"]
    res: tuple[bool, str] = (True, "ok")
    hf = hold_file()
    if hf.exists():
        try:
            note = hf.read_text().strip()
        except OSError:
            note = ""
        res = (False, "manual hold" + (f": {note}" if note else ""))
    elif busy_hook_active(cfg):
        res = (False, "host busy hook reported active workload")
    elif starting and mem_available_gib() < float(g.get("min_available_gib", 3.0)):
        res = (False, f"only {mem_available_gib():.1f} GiB RAM available (needs {g.get('min_available_gib', 3.0)})")
    elif starting:
        vram = vram_free_gib()
        if vram is not None and vram < float(g.get("min_free_vram_gib", 10.0)):
            res = (False, f"only {vram:.1f} GiB VRAM free (needs {g.get('min_free_vram_gib', 10.0)}; another model loaded?)")
    _cache["t"], _cache["v"] = now, res
    return res
