"""gpu-tts command line (stdlib only, system python).

  gpu-tts speak [TEXT|-]           speak now via the configured fallback chain
  gpu-tts render INPUT -o OUT      render a SpeechML/plain script to mp3/m4a/ogg/wav with chapters
  gpu-tts status | start | warm | stop | voices | test | config
  gpu-tts voice-add NAME FILE.wav  register a reference voice (5-15 s of clean speech) and calibrate its loudness
  gpu-tts voice-default LANG NAME  choose the default voice for nl/en
  gpu-tts engine ORDER...          set the fallback order, e.g. `gpu-tts engine gpu edge piper`
  gpu-tts guard | hold [why] | release   admission guard (RAM/VRAM/hook) and manual hold
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import client, config


def _read_text(arg: str | None) -> str:
    if arg in (None, "-"):
        return sys.stdin.read()
    p = Path(arg)
    if p.exists() and len(arg) < 4096:
        return p.read_text(encoding="utf-8")
    return arg


def cmd_speak(a) -> int:
    text = _read_text(a.text)
    res = client.speak(text, lang=a.lang, voice=a.voice, engine=a.engine, play=not a.no_play, interrupt=not a.no_interrupt,
                       markdown=not a.raw_text, comments=a.comments, normalise=not a.no_normalise, steps=a.steps)
    if a.json or a.no_play:
        print(json.dumps(res))
    return 0 if res.get("engine") != "none" else 1


def cmd_status(a) -> int:
    st = client.daemon_state()
    if not st:
        print("daemon: not running (starts on demand; `gpu-tts warm` starts it now)")
    else:
        try:
            s = client.call({"op": "status"})
            print(f"daemon: running, pid {s['pid']}, up {s['uptime']}s, jobs done {s['jobs_done']}, idle {s['idle_s']}s of {s['idle_limit_s']}s")
            if "vram_used_mb" in s:
                print(f"gpu memory: {s['vram_used_mb']} of {s['vram_total_mb']} MB in use (model allocations {s['vram_allocated_mb']} MB)")
            print("voices:", ", ".join(s["voices"]))
        except Exception as e:
            print("daemon: state file present but not answering:", e)
    cfg = config.load()
    print("fallback order:", " > ".join(cfg["client"]["order"]), "| default voices:", cfg["voices"])
    return 0


def cmd_start(a) -> int:
    client.ensure_started()
    print("starting (model load takes ~30-60s; live speech falls back to Edge/Piper meanwhile)")
    return 0


def cmd_warm(a) -> int:
    if not client.daemon_state():
        from . import guard
        ok, why = guard.check()
        if not ok:
            print(f"not starting: {why}")
            return 3
    via = client.ensure_started()
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        if client.daemon_state():
            print(f"ready after {time.time() - t0:.0f}s")
            return 0
        elapsed = time.time() - t0
        if via == "systemd" and elapsed >= 2.0:
            fail = client.systemd_unit_failure(allow_inactive=elapsed >= 5.0)
            if fail:
                print(f"daemon failed to start ({fail}); see", config.LOG_FILE)
                return 1
        time.sleep(1.5)
    print("timed out; see", config.LOG_FILE)
    return 1


def cmd_stop(a) -> int:
    try:
        if not client.daemon_state():
            raise ConnectionError("not running")      # never connect to the socket just to stop: that would start the daemon
        client.call({"op": "stop"}, timeout=3)
    except Exception:
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "stop", config.SERVICE_NAME], capture_output=True)
    print("stopped")
    return 0


def cmd_voices(a) -> int:
    cfg = config.load()
    for p in sorted(config.VOICES_DIR.glob("*.wav")):
        meta = {}
        try:
            meta = json.loads(p.with_suffix(".json").read_text())
        except Exception:
            pass
        d = " (default)" if p.stem in cfg["voices"].values() else ""
        print(f"{p.stem}{d}  gain {meta.get('gain', 1.0)}  {meta.get('design', '')[:70]}")
    return 0


def cmd_config(a) -> int:
    print(json.dumps(config.load(), indent=1))
    return 0


def cmd_test(a) -> int:
    ok = True
    for lang, txt in (("en", "Testing the local voice. All checks passed."), ("nl", "Ik test de lokale stem. Alle controles zijn geslaagd.")):
        t = time.time()
        r = client.speak(txt, lang=lang, engine="gpu", play=False)
        dt = time.time() - t
        print(lang, r, f"wall {dt:.2f}s")
        ok &= r.get("engine") == "gpu"
    return 0 if ok else 1


def _set_config_value(section: str, key: str, value_toml: str) -> None:
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    text = config.CONFIG_FILE.read_text() if config.CONFIG_FILE.exists() else ""
    sec = re.search(rf"^\[{re.escape(section)}\]\s*$", text, re.M)
    line = f"{key} = {value_toml}"
    if not sec:
        text = text.rstrip() + f"\n\n[{section}]\n{line}\n"
    else:
        start = sec.end()
        nxt = re.search(r"^\[", text[start:], re.M)
        end = start + nxt.start() if nxt else len(text)
        body = text[start:end]
        if re.search(rf"^{re.escape(key)}\s*=", body, re.M):
            body = re.sub(rf"^{re.escape(key)}\s*=.*$", line, body, flags=re.M)
        else:
            body = body.rstrip("\n") + f"\n{line}\n"
        text = text[:start] + body + ("\n" if nxt and not body.endswith("\n\n") else "") + text[end:]
    config.CONFIG_FILE.write_text(text.lstrip("\n"))


def cmd_voice_default(a) -> int:
    if a.lang not in ("nl", "en"):
        print("lang must be nl or en"); return 2
    if not (config.VOICES_DIR / f"{a.name}.wav").exists():
        print("unknown voice; see `gpu-tts voices`"); return 2
    _set_config_value("voices", a.lang, json.dumps(a.name))
    try:
        if client.daemon_state():
            client.call({"op": "forget"}, timeout=3)
    except Exception:
        pass
    print(f"default {a.lang} voice = {a.name} (the running daemon picks it up after `gpu-tts stop`)")
    return 0


def cmd_engine(a) -> int:
    for e in a.order:
        if e not in ("gpu", "edge", "piper"):
            print("engines: gpu edge piper"); return 2
    _set_config_value("client", "order", json.dumps(a.order))
    print("fallback order:", " > ".join(a.order))
    return 0


def cmd_calibrate(a) -> int:
    if not client.daemon_state():
        print("start the daemon first: gpu-tts warm"); return 1
    names = a.names or [p.stem for p in sorted(config.VOICES_DIR.glob("*.wav"))]
    for n in names:
        for kind, ev in client.stream({"op": "calibrate", "voice": n, "priority": "interactive", "interrupt": False}, first_timeout=240, idle_timeout=240):
            if kind == "event" and ev.get("event") == "calibrated":
                print(f"{n}: gain {ev['gain']}")
    client.call({"op": "forget"}, timeout=5)
    return 0


def cmd_guard(a) -> int:
    from . import guard
    running = client.daemon_state() is not None
    ok, why = guard.check(starting=not running)
    print(("allowed" if ok else "blocked") + f": {why}" + (" (daemon already running)" if running else ""))
    return 0 if ok else 1


def cmd_hold(a) -> int:
    from . import guard
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    guard.hold_file().write_text(" ".join(a.reason) + "\n")
    cmd_stop(a)
    print("hold set: the GPU voice stays off (fallback engines remain available). Release with: gpu-tts release")
    return 0


def cmd_release(a) -> int:
    from . import guard
    try:
        guard.hold_file().unlink()
    except FileNotFoundError:
        pass
    print("hold released")
    return 0


def cmd_voice_add(a) -> int:
    config.VOICES_DIR.mkdir(parents=True, exist_ok=True)
    dst = config.VOICES_DIR / f"{a.name}.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a.file, "-t", "15", "-ac", "1", "-ar", "48000", "-af", "loudnorm=I=-20:TP=-2",
                        "-sample_fmt", "s16", str(dst)])
    if r.returncode != 0:
        print("ffmpeg failed"); return 1
    meta = {"name": a.name, "lang": a.lang or ("nl" if a.name.startswith("nl") else "en"), "source": Path(a.file).name, "design": a.note or "", "gain": 1.0}
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    if client.daemon_state():
        client.call({"op": "forget"}, timeout=3)
        try:
            r2 = client.call({"op": "calibrate", "voice": a.name, "priority": "interactive"}, timeout=120)
            print("calibrated:", r2)
        except Exception as e:
            print("calibration skipped:", e)
    else:
        print("voice saved; start the daemon (`gpu-tts warm`) and run `gpu-tts calibrate` to calibrate its loudness")
    return 0


def _ffmpeg_chapters(marks: list[dict], total: float, title: str | None) -> str:
    lines = [";FFMETADATA1"]
    if title:
        lines.append(f"title={title}")
    for i, m in enumerate(marks):
        end = marks[i + 1]["t"] if i + 1 < len(marks) else total
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(m['t'] * 1000)}", f"END={int(max(end, m['t'] + 0.5) * 1000)}", f"title={m['name']}"]
    return "\n".join(lines) + "\n"


def cmd_render(a) -> int:
    text = _read_text(a.input)
    out = Path(a.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not client.daemon_state():
        from . import guard
        ok, why = guard.check()
        if not ok:
            print(f"GPU voice unavailable: {why}. Release the hold (`gpu-tts release`) or free GPU/RAM and retry.")
            return 3
        via = client.ensure_started()
        print("starting the GPU daemon ...", flush=True)
        t0 = time.time()
        while not client.daemon_state():
            elapsed = time.time() - t0
            if via == "systemd" and elapsed >= 2.0:
                fail = client.systemd_unit_failure(allow_inactive=elapsed >= 5.0)
                if fail:
                    print(f"daemon failed to start ({fail}); see", config.LOG_FILE); return 1
            if elapsed > 400:
                print("daemon did not start; see", config.LOG_FILE); return 1
            time.sleep(2)
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="tts-render-", dir=str(config.TMP_DIR)))
    wav = tmpdir / "render.wav"
    req = {"op": "speak", "text": text, "lang": a.lang, "voice": a.voice, "priority": "batch", "mode": "file", "out": str(wav),
           "comments": not a.keep_comments, "normalise": not a.no_normalise, "interrupt": False}
    if a.steps:
        req["steps"] = a.steps
    t0 = time.time()
    done = None
    keep_tmpdir = False
    try:
        try:
            for kind, ev in client.stream(req, first_timeout=3600, idle_timeout=3 * 3600):
                if kind != "event":
                    continue
                if ev.get("event") == "progress":
                    el = time.time() - t0
                    print(f"\r  {ev['done']}/{ev['total']} chunks, {ev['audio_s']:.0f}s audio, {el:.0f}s elapsed", end="", flush=True)
                elif ev.get("event") == "done":
                    done = ev
                elif ev.get("event") == "error":
                    print("\nerror:", ev.get("message")); return 1
        except Exception as e:
            print("\nrender failed:", e); return 1
        print()
        if not done or not wav.exists():
            print("no audio produced"); return 1
        fmt = out.suffix.lower().lstrip(".") or "mp3"
        if fmt == "wav":
            shutil.move(str(wav), str(out))
        else:
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(wav)]
            meta_file = tmpdir / "meta.txt"
            if done.get("marks"):
                meta_file.write_text(_ffmpeg_chapters(done["marks"], done["duration"], a.title), encoding="utf-8")
                cmd += ["-i", str(meta_file), "-map_metadata", "1", "-map_chapters", "1"]
            elif a.title:
                cmd += ["-metadata", f"title={a.title}"]
            if not a.no_loudnorm:
                cmd += ["-af", "loudnorm=I=-18:TP=-2:LRA=11"]
            if fmt == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", a.bitrate, "-id3v2_version", "3"]
            elif fmt in ("m4a", "aac"):
                cmd += ["-c:a", "aac", "-b:a", a.bitrate]
            elif fmt in ("ogg", "opus"):
                cmd += ["-c:a", "libopus", "-b:a", a.bitrate]
            cmd.append(str(out))
            if subprocess.run(cmd).returncode != 0:
                keep_tmpdir = True
                print("ffmpeg conversion failed; the raw render stays at", wav); return 1
    finally:
        if not keep_tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"{out}  {done['duration'] / 60:.1f} min of audio, rendered in {(time.time() - t0) / 60:.1f} min, {len(done.get('marks') or [])} chapters")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gpu-tts", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speak"); s.add_argument("text", nargs="?")
    s.add_argument("--lang", choices=["nl", "en"]); s.add_argument("--voice"); s.add_argument("--engine", choices=["gpu", "edge", "piper", "auto"])
    s.add_argument("--no-play", action="store_true"); s.add_argument("--no-interrupt", action="store_true"); s.add_argument("--raw-text", action="store_true")
    s.add_argument("--comments", action="store_true"); s.add_argument("--no-normalise", action="store_true"); s.add_argument("--steps", type=int)
    s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_speak)
    r = sub.add_parser("render"); r.add_argument("input", help="file, '-' for stdin, or literal text"); r.add_argument("-o", "--output", required=True)
    r.add_argument("--lang", choices=["nl", "en"]); r.add_argument("--voice"); r.add_argument("--steps", type=int); r.add_argument("--title")
    r.add_argument("--bitrate", default="96k"); r.add_argument("--no-loudnorm", action="store_true"); r.add_argument("--no-normalise", action="store_true")
    r.add_argument("--keep-comments", action="store_true", help="do not treat lines starting with # as comments")
    r.set_defaults(fn=cmd_render)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("start").set_defaults(fn=cmd_start)
    w = sub.add_parser("warm"); w.add_argument("--timeout", type=int, default=300); w.set_defaults(fn=cmd_warm)
    sub.add_parser("stop").set_defaults(fn=cmd_stop)
    sub.add_parser("voices").set_defaults(fn=cmd_voices)
    sub.add_parser("test").set_defaults(fn=cmd_test)
    sub.add_parser("config").set_defaults(fn=cmd_config)
    vd = sub.add_parser("voice-default"); vd.add_argument("lang"); vd.add_argument("name"); vd.set_defaults(fn=cmd_voice_default)
    va = sub.add_parser("voice-add"); va.add_argument("name"); va.add_argument("file"); va.add_argument("--lang"); va.add_argument("--note"); va.set_defaults(fn=cmd_voice_add)
    sub.add_parser("guard").set_defaults(fn=cmd_guard)
    ho = sub.add_parser("hold"); ho.add_argument("reason", nargs="*"); ho.set_defaults(fn=cmd_hold)
    sub.add_parser("release").set_defaults(fn=cmd_release)
    ca = sub.add_parser("calibrate"); ca.add_argument("names", nargs="*"); ca.set_defaults(fn=cmd_calibrate)
    en = sub.add_parser("engine"); en.add_argument("order", nargs="+"); en.set_defaults(fn=cmd_engine)
    args = ap.parse_args(argv)
    return args.fn(args)


def main_render(argv=None) -> int:
    return main(["render", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    sys.exit(main())
