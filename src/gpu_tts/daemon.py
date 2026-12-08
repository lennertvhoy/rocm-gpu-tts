"""rocm-gpu-tts daemon: keeps VoxCPM2 warm on the GPU and serves speech over a Unix socket.

Start it through systemd socket activation (rocm-gpu-tts.socket / rocm-gpu-tts.service) or manually:
    python -m gpu_tts.daemon
Interactive requests pre-empt batch requests (tts-render) at chunk granularity.
The daemon exits after `daemon.idle_minutes` without work, freeing VRAM and RAM.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import queue
import signal
import socket
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from . import config, speechml
from .ipc import frame, jframe

log = logging.getLogger("rocm-gpu-tts")


class Job:
    _seq = 0

    def __init__(self, req: dict, cfg: dict):
        Job._seq += 1
        self.id = Job._seq
        self.req = req
        self.cfg = cfg
        self.priority = 0 if req.get("priority", "interactive") == "interactive" else 1
        self.mode = req.get("mode", "stream")
        self.q: "queue.Queue[bytes]" = queue.Queue()
        self.cancel = threading.Event()
        self.finished = False
        self.created = time.time()
        self.first_audio_at: Optional[float] = None
        self.samples = 0                       # samples emitted so far (for marks / duration)
        self.marks: list[dict] = []
        self.audio: list[np.ndarray] = []      # file mode
        self.work: collections.deque = collections.deque()
        self.sr = config.SAMPLE_RATE
        d = cfg["daemon"]
        self.steps = int(req.get("steps") or d["steps"])
        self.cfg_value = float(req.get("cfg") or d["cfg"])
        self.kind = req.get("op", "speak")
        self.total_chunks = 0
        self.done_chunks = 0

    # -- planning
    def plan(self) -> None:
        d = self.cfg["daemon"]
        text = self.req.get("text", "")
        lang = self.req.get("lang") or None
        items = speechml.parse(text, default_lang=lang, comments=bool(self.req.get("comments")),
                               normalise=bool(self.req.get("normalise", True)), para_pause=float(d["gap_paragraph"]))
        for it in items:
            if isinstance(it, speechml.Pause):
                self.work.append(("pause", it.seconds))
            elif isinstance(it, speechml.Mark):
                self.work.append(("mark", it.name))
            else:
                voice = self.resolve_voice(it.voice or self.req.get("voice"), it.lang)
                for kind, val in speechml.chunk(it.text, int(d["max_chunk_chars"]), float(d["gap_sentence"]), float(d["gap_paragraph"])):
                    if kind == "pause":
                        self.work.append(("pause", val))
                    else:
                        self.work.append(("text", val, voice, it))
                        self.total_chunks += 1

    def resolve_voice(self, name: Optional[str], lang: str) -> str:
        v = self.cfg["voices"]
        if not name:
            return v.get(lang) or v.get("en")
        if "-" not in name and (config.VOICES_DIR / f"{lang}-{name}.wav").exists():
            return f"{lang}-{name}"
        return name

    # -- output
    def put(self, payload: bytes) -> None:
        if not self.cancel.is_set():
            self.q.put(payload)

    def emit_pcm(self, a: np.ndarray, gain: float) -> None:
        if self.mode == "stream":
            from .engine import to_pcm16
            self.put(frame(b"A", to_pcm16(a, gain)))
            if self.first_audio_at is None:
                self.first_audio_at = time.time()
        self.samples += len(a)

    def emit_silence(self, seconds: float) -> None:
        n = int(seconds * self.sr)
        if n <= 0:
            return
        z = np.zeros(n, np.float32)
        if self.mode == "stream":
            self.put(frame(b"A", z.astype("<i2").tobytes()))
        else:
            self.audio.append(z)
        self.samples += n

    def finish(self, extra: Optional[dict] = None) -> None:
        if self.finished:
            return
        self.finished = True
        msg = {"event": "done", "job": self.id, "cancelled": self.cancel.is_set(), "duration": round(self.samples / self.sr, 2),
               "marks": self.marks, "latency": round((self.first_audio_at or time.time()) - self.created, 3)}
        if extra:
            msg.update(extra)
        self.q.put(jframe(msg))


class Scheduler:
    def __init__(self):
        self.cv = threading.Condition()
        self.lists = {0: collections.deque(), 1: collections.deque()}
        self.shutdown = False

    def add(self, job: Job) -> None:
        with self.cv:
            self.lists[job.priority].append(job)
            self.cv.notify_all()

    def remove(self, job: Job) -> None:
        with self.cv:
            for dq in self.lists.values():
                if job in dq:
                    dq.remove(job)

    def cancel_interactive_except(self, keep: Job) -> None:
        with self.cv:
            for j in list(self.lists[0]):
                if j is not keep:
                    j.cancel.set()
            self.cv.notify_all()

    def interactive_waiting(self) -> bool:
        with self.cv:
            return any(not j.cancel.is_set() for j in self.lists[0])

    def busy(self) -> bool:
        with self.cv:
            return bool(self.lists[0] or self.lists[1])

    def next_job(self) -> Optional[Job]:
        with self.cv:
            while not self.shutdown:
                for p in (0, 1):
                    if self.lists[p]:
                        return self.lists[p][0]
                self.cv.wait(timeout=1.0)
        return None


class Daemon:
    def __init__(self):
        self.cfg = config.load()
        self.sched = Scheduler()
        self.engine = None
        self.last_activity = time.time()
        self.started = time.time()
        self.jobs_done = 0
        self.conns = 0
        self.lock = threading.Lock()

    # -- worker
    def worker(self) -> None:
        while True:
            job = self.sched.next_job()
            if job is None:
                return
            try:
                self.step(job)
            except Exception:
                log.exception("job %s failed", job.id)
                job.q.put(jframe({"event": "error", "message": "synthesis failed (see daemon log)"}))
                job.cancel.set()
            if job.cancel.is_set() or not job.work:
                self.sched.remove(job)
                if job.mode == "file" and not job.cancel.is_set():
                    self.write_file(job)
                job.finish()
                self.jobs_done += 1
            self.last_activity = time.time()

    def step(self, job: Job) -> None:
        if job.cancel.is_set():
            job.work.clear()
            return
        if job.kind == "calibrate":
            g = self.engine.calibrate(job.req["voice"], float(self.cfg["daemon"]["target_rms"]))
            job.q.put(jframe({"event": "calibrated", "voice": job.req["voice"], "gain": g}))
            job.work.clear()
            return
        w = job.work[0]
        if w[0] == "pause":
            job.emit_silence(float(w[1])); job.work.popleft(); return
        if w[0] == "mark":
            job.marks.append({"name": w[1], "t": round(job.samples / job.sr, 3)}); job.work.popleft(); return
        _, text, voice, say = w
        gain = self.engine.gain(voice) * 10 ** (say.volume_db / 20.0)
        batch = job.priority == 1
        collected: list[np.ndarray] = []
        aborted = False

        def abort() -> bool:
            return job.cancel.is_set() or (batch and self.sched.interactive_waiting())

        t0 = time.time()
        for a in self.engine.stream(text, voice, say.style, job.steps, job.cfg_value, abort=abort):
            if job.mode == "stream":
                job.emit_pcm(a, gain)
            else:
                collected.append(a * gain)
        if abort() and not job.cancel.is_set():
            aborted = True           # pre-empted by an interactive request: redo this chunk later
        if aborted:
            log.info("job %s chunk pre-empted, will redo", job.id)
            return
        if job.mode == "file" and collected:
            a = np.concatenate(collected)
            if abs(say.rate - 1.0) > 0.02:
                from .engine import stretch
                a = stretch(a, self.engine.sr, say.rate)
            job.audio.append(a)
            job.samples += len(a)
        log.info("job %s chunk %.1fs audio in %.1fs: %r", job.id, (job.samples / job.sr), time.time() - t0, text[:50])
        job.work.popleft()
        job.done_chunks += 1
        if job.mode == "file":
            job.q.put(jframe({"event": "progress", "done": job.done_chunks, "total": job.total_chunks, "audio_s": round(job.samples / job.sr, 1)}))

    def write_file(self, job: Job) -> None:
        out = Path(job.req["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        a = np.concatenate(job.audio) if job.audio else np.zeros(0, np.float32)
        pcm = (np.clip(a, -0.99, 0.99) * 32767.0).astype("<i2")
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(config.SAMPLE_RATE)
            w.writeframes(pcm.tobytes())

    # -- connections
    def handle(self, conn: socket.socket) -> None:
        with self.lock:
            self.conns += 1
        try:
            f = conn.makefile("rb")
            line = f.readline()
            if not line:
                return
            req = json.loads(line)
            op = req.get("op", "speak")
            if op in ("speak", "calibrate"):       # status/ping polling must not keep the model resident
                self.last_activity = time.time()
            if op == "ping":
                conn.sendall(jframe({"event": "pong", "pid": os.getpid()})); return
            if op == "status":
                conn.sendall(jframe(self.status())); return
            if op == "stop":
                conn.sendall(jframe({"event": "stopping"})); self.exit_now("stop requested"); return
            if op == "forget":
                self.engine.caches.clear(); conn.sendall(jframe({"event": "forgot"})); return
            if op == "voices":
                conn.sendall(jframe({"event": "voices", "voices": self.engine.list_voices(), "defaults": self.cfg["voices"]})); return
            if op not in ("speak", "calibrate"):
                conn.sendall(jframe({"event": "error", "message": f"unknown op {op}"})); return
            job = Job(req, self.cfg)
            if op == "speak":
                job.plan()
                if not job.work:
                    conn.sendall(jframe({"event": "done", "duration": 0})); return
            else:
                job.work.append(("calibrate",))
            if job.priority == 0 and req.get("interrupt", True):
                self.sched.cancel_interactive_except(job)
            conn.sendall(jframe({"event": "accepted", "job": job.id, "sr": config.SAMPLE_RATE, "fmt": "s16le", "channels": 1}))
            self.sched.add(job)
            while True:
                payload = job.q.get()
                try:
                    conn.sendall(payload)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    job.cancel.set()
                    break
                if payload[:1] == b"J":
                    try:
                        if json.loads(payload[5:]).get("event") in ("done", "error", "calibrated"):
                            if job.finished or job.kind == "calibrate":
                                break
                    except Exception:
                        pass
        except Exception:
            log.exception("connection failed")
        finally:
            with self.lock:
                self.conns -= 1
            try:
                conn.close()
            except OSError:
                pass

    def status(self) -> dict:
        info = {"event": "status", "pid": os.getpid(), "uptime": round(time.time() - self.started), "jobs_done": self.jobs_done,
                "busy": self.sched.busy(), "idle_s": round(time.time() - self.last_activity),
                "idle_limit_s": int(self.cfg["daemon"]["idle_minutes"]) * 60, "voices": self.engine.list_voices() if self.engine else []}
        try:
            import torch
            free, total = torch.cuda.mem_get_info()
            info["vram_used_mb"] = round((total - free) / 1e6); info["vram_total_mb"] = round(total / 1e6)
            info["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6)
        except Exception:
            pass
        return info

    def exit_now(self, why: str) -> None:
        log.info("exiting: %s", why)
        try:
            config.STATE_FILE.unlink()
        except FileNotFoundError:
            pass
        logging.shutdown()
        os._exit(0)

    def watchdog(self) -> None:
        from . import guard
        last_guard = 0.0
        while True:
            time.sleep(15)
            check_every = int(self.cfg.get("guard", {}).get("check_seconds", 30))
            if time.time() - last_guard >= check_every:
                last_guard = time.time()
                ok, why = guard.check(self.cfg, starting=False)
                if not ok:
                    self.exit_now(f"guard: {why}")
                vf = guard.vram_free_gib()
                if vf is not None and vf < float(self.cfg["guard"].get("yield_vram_gib", 1.0)) and not self.sched.busy() and self.conns == 0:
                    self.exit_now(f"yielding VRAM ({vf:.1f} GiB free)")
            limit = int(self.cfg["daemon"]["idle_minutes"]) * 60
            if limit and not self.sched.busy() and self.conns == 0 and time.time() - self.last_activity > limit:
                self.exit_now(f"idle for {limit // 60} min")

    # -- main
    def serve(self) -> None:
        from . import guard
        ok, why = guard.check(self.cfg, starting=True)
        if not ok:
            log.info("not starting: %s", why)
            self.refuse_pending(why)
            sys.exit(0)
        from .engine import Engine
        try:
            self.engine = Engine(self.cfg)
        except BaseException as e:
            log.exception("engine failed to load")
            self.refuse_pending(f"engine failed to load: {e}")
            raise
        try:                       # hand freed CPU memory back to the OS (the weights live on the GPU)
            import ctypes, gc
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        threading.Thread(target=self.worker, daemon=True, name="worker").start()
        threading.Thread(target=self.watchdog, daemon=True, name="watchdog").start()
        srv = self.listen_socket()
        config.STATE_FILE.write_text(json.dumps({"ready": True, "pid": os.getpid(), "since": time.time()}))
        self.last_activity = time.time()
        log.info("ready (pid %d)", os.getpid())
        signal.signal(signal.SIGTERM, lambda *_: self.exit_now("SIGTERM"))
        signal.signal(signal.SIGINT, lambda *_: self.exit_now("SIGINT"))
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()

    def refuse_pending(self, why: str) -> None:
        """Socket-activated but unable to serve: answer queued clients with an error frame and close them.
        An unaccepted connection would make systemd restart this service in a loop until its start limit
        marks the socket failed."""
        if os.environ.get("LISTEN_FDS") != "1" or os.environ.get("LISTEN_PID") != str(os.getpid()):
            return
        try:
            srv = socket.fromfd(3, socket.AF_UNIX, socket.SOCK_STREAM)
            srv.setblocking(False)
            for _ in range(64):
                try:
                    conn, _ = srv.accept()
                except (BlockingIOError, InterruptedError):
                    break
                try:
                    conn.sendall(jframe({"event": "error", "error": "unavailable", "reason": why}))
                except OSError:
                    pass
                conn.close()
        except Exception:
            log.exception("refuse_pending failed")

    def listen_socket(self) -> socket.socket:
        if os.environ.get("LISTEN_FDS") == "1" and os.environ.get("LISTEN_PID") == str(os.getpid()):
            return socket.fromfd(3, socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            config.SOCKET_PATH.unlink()
        except FileNotFoundError:
            pass
        config.SOCKET_PATH.parent.mkdir(parents=True, exist_ok=True)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(config.SOCKET_PATH))
        os.chmod(config.SOCKET_PATH, 0o600)
        s.listen(16)
        return s


def main() -> None:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(config.LOG_FILE), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config.STATE_FILE.unlink()
    except FileNotFoundError:
        pass
    Daemon().serve()


if __name__ == "__main__":
    main()
