"""Framing for the daemon socket (stdlib only). Client -> daemon: one JSON line. Daemon -> client: frames.

frame = 1 byte kind ('J' json event, 'A' raw s16le mono PCM) + 4 byte big-endian length + payload
"""
from __future__ import annotations

import json
import struct


def frame(kind: bytes, payload: bytes) -> bytes:
    return kind + struct.pack(">I", len(payload)) + payload


def jframe(obj: dict) -> bytes:
    return frame(b"J", json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def read_exact(f, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return buf
        buf += chunk
    return buf


def read_frame(f):
    hdr = read_exact(f, 5)
    if len(hdr) < 5:
        return None
    n = struct.unpack(">I", hdr[1:])[0]
    payload = read_exact(f, n)
    if len(payload) < n:
        return None
    return hdr[:1], payload
