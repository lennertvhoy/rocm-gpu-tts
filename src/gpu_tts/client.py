"""Thin client for the rocm-gpu-tts daemon (stdlib only; runs under the system python).

speak(): GPU daemon -> Edge TTS -> Piper fallback chain with 'newest utterance wins' semantics.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

from . import config
from .clean import clean_markdown
from .ipc import read_frame
from .lang import detect

EDGE_TMP_PREFIX = "rocm-gpu-tts-edge-"


# ----------------------------------------------------------------------------- daemon control
def daemon_state() -> Optional[dict]:
    try:
        st = json.loads(config.STATE_FILE.read_text())
        os.kill(int(st["pid"]), 0)
        return st
    except (FileNotFoundError, ValueError, KeyError, ProcessLookupError, PermissionError, json.JSONDecodeError):
        return None


def ensure_started() -> Optional[str]:
    """Start the daemon without waiting (socket activation via systemd; plain spawn as a fallback)."""
    if daemon_state():
        return "running"
    from . import guard
    ok, _ = guard.check(use_cache=True)
    if not ok:
        return None                    # live speech keeps working through the Edge/Piper fallback
    for d in (config.TMP_DIR, config.TORCHINDUCTOR_DIR, config.TRITON_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "reset-failed", config.SERVICE_NAME], capture_output=True)
        r = subprocess.run(["systemctl", "--user", "start", "--no-block", config.SERVICE_NAME], capture_output=True)
        if r.returncode == 0:
            return "systemd"
    venv_py = config.APP / "venv" / "bin" / "python"
    py = str(venv_py) if venv_py.exists() else sys.executable
    env = dict(os.environ)
    src_dir = config.APP / "src"
    if src_dir.exists() and not env.get("PYTHONPATH"):
        env["PYTHONPATH"] = str(src_dir)
    env.setdefault("HF_HOME", str(config.HF_DIR))
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("MIOPEN_FIND_MODE", "FAST")
    env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    env.setdefault("TMPDIR", str(config.TMP_DIR))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(config.TORCHINDUCTOR_DIR))
    env.setdefault("TRITON_CACHE_DIR", str(config.TRITON_DIR))
    subprocess.Popen([py, "-m", "gpu_tts.daemon"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return "spawn"


def systemd_unit_failure(*, allow_inactive: bool = False) -> Optional[str]:
    """Return a concise failure string if the daemon systemd unit crashed (or exited early when allow_inactive=True)."""
    try:
        r = subprocess.run(
            ["systemctl", "--user", "show", "-p", "ActiveState,SubState,Result,ExecMainStatus", config.SERVICE_NAME],
            capture_output=True, text=True, timeout=4,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    kv: dict[str, str] = {}
    for ln in r.stdout.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            kv[k.strip()] = v.strip()
    active = kv.get("ActiveState", "")
    sub = kv.get("SubState", "")
    result = kv.get("Result", "")
    status = kv.get("ExecMainStatus", "")
    if active != "failed" and not (allow_inactive and active == "inactive" and sub == "dead"):
        return None
    detail = ""
    try:
        jr = subprocess.run(
            ["journalctl", "--user", "-u", config.SERVICE_NAME, "-n", "6", "--no-pager", "-o", "cat"],
            capture_output=True, text=True, timeout=4,
        )
        if jr.returncode == 0:
            lines = [ln.strip() for ln in jr.stdout.splitlines() if ln.strip()]
            err_lines = [ln for ln in lines if any(tok in ln for tok in ("ERROR", "Error", "Exception", "Traceback", "Failed", "quota"))]
            detail = (err_lines[-1] if err_lines else (lines[-1] if lines else ""))[:160]
    except (OSError, subprocess.SubprocessError):
        pass
    base = f"failed ({result}, status={status})" if active == "failed" else f"exited early ({result}, status={status})"
    return f"{base}: {detail}" if detail else base


def connect(timeout: float = 1.0) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(str(config.SOCKET_PATH))
    return s


def call(req: dict, timeout: float = 5.0) -> dict:
    """One-shot request with a single JSON answer (status, voices, stop, ...)."""
    s = connect(timeout)
    try:
        s.sendall((json.dumps(req) + "\n").encode())
        f = s.makefile("rb")
        fr = read_frame(f)
        return json.loads(fr[1]) if fr else {}
    finally:
        s.close()


def stream(req: dict, first_timeout: float = 2.5, idle_timeout: float = 120.0) -> Iterator[tuple[str, object]]:
    """Yield ('event', dict) and ('pcm', bytes) from the daemon. Raises TimeoutError before the first frame."""
    s = connect(1.0)
    try:
        s.sendall((json.dumps(req) + "\n").encode())
        s.settimeout(first_timeout)
        f = s.makefile("rb")
        got_first = False
        while True:
            try:
                fr = read_frame(f)
            except (socket.timeout, TimeoutError):
                raise TimeoutError("no frame from daemon") if not got_first else TimeoutError("stalled")
            if fr is None:
                return
            kind, payload = fr
            if not got_first and kind == b"A":
                got_first = True
                s.settimeout(idle_timeout)
            if kind == b"J":
                ev = json.loads(payload)
                yield "event", ev
                if ev.get("event") in ("done", "error"):
                    if ev.get("event") == "done":
                        return
            else:
                yield "pcm", payload
    finally:
        s.close()


# ----------------------------------------------------------------------------- playback helpers
def _kill_previous() -> None:
    try:
        old = int(config.PID_FILE.read_text().strip())
        if old != os.getpid():
            cmd = Path(f"/proc/{old}/cmdline").read_bytes()
            if b"gpu_tts" in cmd or b"gpu-tts" in cmd:
                os.kill(old, signal.SIGTERM)
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        pass
    if shutil.which("pkill"):
        subprocess.run(["pkill", "-f", f"vlc .*{config.RUN_DIR}/{EDGE_TMP_PREFIX}"], capture_output=True)
    try:
        config.PID_FILE.write_text(str(os.getpid()))
    except OSError:
        pass


def _player(cfg: dict, rate: int = config.SAMPLE_RATE) -> subprocess.Popen:
    """Raw PCM player. paplay (PulseAudio protocol) is tried first because it reliably outputs
    raw PCM under PipeWire's PulseAudio bridge, followed by pw-cat and ffplay."""
    want = cfg["client"].get("player", "paplay")
    cmds = {
        "paplay": ["paplay", "--raw", f"--rate={rate}", "--channels=1", "--format=s16le", "--latency-msec=120", "--client-name=rocm-gpu-tts"],
        "pw-cat": ["pw-cat", "--playback", "--format", "s16", "--rate", str(rate), "--channels", "1", "--latency", "120ms", "--media-role", "Assistant", "-"],
        "ffplay": ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-"],
    }
    for name in [want] + [n for n in cmds if n != want]:
        if shutil.which(cmds[name][0]):
            return subprocess.Popen(cmds[name], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raise FileNotFoundError("no audio player found (paplay, pw-cat, ffplay)")


# ----------------------------------------------------------------------------- engines
def speak_gpu(text: str, *, lang: Optional[str], voice: Optional[str], play: bool, interrupt: bool, cfg: dict,
              comments: bool = False, normalise: bool = True, steps: Optional[int] = None) -> Optional[dict]:
    """Return a result dict on success, None if the GPU engine was unavailable before any audio played."""
    st = daemon_state()
    if not st:
        ensure_started()
        return None
    req = {"op": "speak", "text": text, "lang": lang, "voice": voice, "priority": "interactive", "mode": "stream",
           "interrupt": interrupt, "comments": comments, "normalise": normalise}
    if steps:
        req["steps"] = steps
    player: Optional[subprocess.Popen] = None
    nbytes = 0
    t0 = time.time()
    first = None
    try:
        for kind, val in stream(req, first_timeout=float(cfg["client"]["first_frame_timeout"])):
            if kind == "pcm":
                if first is None:
                    first = time.time() - t0
                    if play:
                        player = _player(cfg)
                nbytes += len(val)
                if player is not None:
                    try:
                        player.stdin.write(val)
                        player.stdin.flush()
                    except (BrokenPipeError, OSError):
                        break
            elif val.get("event") == "error" and nbytes == 0:
                return None
    except (TimeoutError, ConnectionError, FileNotFoundError, OSError):
        if nbytes == 0:
            return None
    finally:
        if player is not None:
            try:
                player.stdin.close()
            except OSError:
                pass
            player.wait()
    if nbytes == 0:
        return None
    return {"engine": "gpu", "audio_s": round(nbytes / 2 / config.SAMPLE_RATE, 2), "first_audio_s": round(first or 0, 2)}


def _strip_markup(text: str) -> str:
    t = re.sub(r"\[(?:pauze|pause|hoofdstuk|chapter|mark)[^\]]*\]", " ", text, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def speak_edge(text: str, lang: str, cfg: dict, voice: Optional[str] = None, play: bool = True) -> Optional[dict]:
    if not shutil.which("edge-tts"):
        return None
    v = voice or cfg["edge"].get(lang) or cfg["edge"]["en"]
    out = config.RUN_DIR / f"{EDGE_TMP_PREFIX}{os.getpid()}.mp3"
    r = subprocess.run(["edge-tts", "--voice", v, "--text", _strip_markup(text), "--write-media", str(out)], capture_output=True)
    if r.returncode != 0 or not out.exists():
        return None
    if play:
        if shutil.which("cvlc"):
            subprocess.run(["cvlc", "--intf", "dummy", "--play-and-exit", str(out)], stdin=subprocess.DEVNULL, capture_output=True)
        elif shutil.which("ffplay"):
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(out)], stdin=subprocess.DEVNULL, capture_output=True)
    try:
        out.unlink()
    except OSError:
        pass
    return {"engine": "edge", "voice": v}


def speak_piper(text: str, lang: str, play: bool = True) -> Optional[dict]:
    exe = shutil.which("piper-say")
    if not exe or not play:
        return None
    r = subprocess.run([exe, "--voice", "nl" if lang == "nl" else "en", _strip_markup(text)], capture_output=True)
    return {"engine": "piper"} if r.returncode == 0 else None


def speak(text: str, *, lang: Optional[str] = None, voice: Optional[str] = None, engine: Optional[str] = None, play: bool = True,
          interrupt: bool = True, markdown: bool = True, comments: bool = False, normalise: bool = True,
          steps: Optional[int] = None) -> dict:
    cfg = config.load()
    if play and interrupt:
        _kill_previous()
    detected = lang or detect(text)
    if markdown and not text.lstrip().startswith("<speak"):
        text = clean_markdown(text, detected)
    if not text.strip():
        return {"engine": "none"}
    order = [engine] if engine and engine != "auto" else list(cfg["client"]["order"])
    if voice and "Neural" in voice and not (engine and engine != "auto"):
        order = [e for e in order if e != "gpu"] or ["edge"]      # an explicit Edge voice name means: use Edge
    for eng in order:
        res = None
        if eng == "gpu":
            res = speak_gpu(text, lang=lang, voice=voice if voice and "Neural" not in voice else None, play=play, interrupt=interrupt,
                            cfg=cfg, comments=comments, normalise=normalise, steps=steps)
        elif eng == "edge":
            res = speak_edge(text, detected, cfg, voice=voice if voice and "Neural" in voice else None, play=play)
        elif eng == "piper":
            res = speak_piper(text, detected, play=play)
        if res:
            return res
    return {"engine": "none"}
