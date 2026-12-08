"""Paths and configuration for rocm-gpu-tts (stdlib only, so the thin client can import it quickly)."""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

HOME = Path.home()
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local" / "share"))
CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config"))
STATE_HOME = Path(os.environ.get("XDG_STATE_HOME", HOME / ".local" / "state"))
RUN_DIR = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))

APP = Path(os.environ.get("ROCM_GPU_TTS_HOME", DATA_HOME / "rocm-gpu-tts"))
HF_DIR = Path(os.environ.get("ROCM_GPU_TTS_HF_HOME", os.environ.get("HF_HOME", APP / "hf")))
CACHE_DIR = Path(os.environ.get("ROCM_GPU_TTS_CACHE_DIR", APP / "cache"))
TMP_DIR = CACHE_DIR / "tmp"
TORCHINDUCTOR_DIR = CACHE_DIR / "torchinductor"
TRITON_DIR = CACHE_DIR / "triton"

CONFIG_DIR = Path(os.environ.get("ROCM_GPU_TTS_CONFIG_DIR", CONFIG_HOME / "rocm-gpu-tts"))
CONFIG_FILE = CONFIG_DIR / "config.toml"
LEXICON_FILE = CONFIG_DIR / "lexicon.tsv"
STATE_DIR = Path(os.environ.get("ROCM_GPU_TTS_STATE_DIR", STATE_HOME / "rocm-gpu-tts"))
SOCKET_PATH = Path(os.environ.get("ROCM_GPU_TTS_SOCKET", RUN_DIR / "rocm-gpu-tts.sock"))
STATE_FILE = RUN_DIR / "rocm-gpu-tts.state"
PID_FILE = RUN_DIR / "rocm-gpu-tts-speak.pid"
VOICES_DIR = Path(os.environ.get("ROCM_GPU_TTS_VOICES_DIR", APP / "voices"))
LOG_FILE = STATE_DIR / "daemon.log"
SERVICE_NAME = os.environ.get("ROCM_GPU_TTS_SERVICE", "rocm-gpu-tts.service")
SAMPLE_RATE = 48000

DEFAULTS: dict = {
    "daemon": {
        "model": "openbmb/VoxCPM2",  # Hugging Face model ID or local path
        "offline": True,             # pass local_files_only=True unless HF_HUB_OFFLINE=0
        "idle_minutes": 20,          # daemon exits (frees VRAM/RAM) after this long without work
        "steps": 6,                  # diffusion steps: 6 is fast, 10 is slightly cleaner
        "cfg": 2.0,
        "kv_cache": 1024,            # static KV-cache length; 1024 is ~2.6x faster than the 8192 default
        "target_rms": 0.07,          # loudness target applied through the per-voice gain
        "gap_sentence": 0.10,        # seconds of silence between sentence chunks
        "gap_paragraph": 0.55,       # seconds between paragraphs (blank line in the source)
        "max_chunk_chars": 230,
    },
    "client": {
        "order": ["gpu", "edge", "piper"],   # fallback order for live speech
        "first_frame_timeout": 2.5,          # seconds to wait for the GPU daemon before falling back
        "player": "paplay",
    },
    "guard": {
        "busy_command": "",           # optional executable/command; non-zero exit or JSON {"busy": true} blocks/unloads the GPU daemon
        "min_available_gib": 3.0,     # do not start the daemon with less free RAM than this
        "min_free_vram_gib": 10.0,    # ... or with less free VRAM (VoxCPM2 peaks near ~10 GiB)
        "yield_vram_gib": 1.0,        # an idle daemon exits when free VRAM falls below this (another workload needs it)
        "check_seconds": 30,          # how often the running daemon re-checks the guard
    },
    "voices": {"nl": "nl-male", "en": "en-male"},
    "edge": {"nl": "nl-BE-ArnaudNeural", "en": "en-US-AndrewMultilingualNeural"},
}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    try:
        with open(CONFIG_FILE, "rb") as f:
            cfg = _merge(cfg, tomllib.load(f))
    except FileNotFoundError:
        pass
    except Exception as e:  # a broken config must never silence the voice
        print(f"rocm-gpu-tts: ignoring broken {CONFIG_FILE}: {e}")
    return cfg
