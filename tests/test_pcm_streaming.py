"""Deterministic synthetic PCM streaming regression tests (no GPU or model required).

Exercises the real IPC framing (gpu_tts.ipc) and client streaming path
(gpu_tts.client.stream and gpu_tts.client.speak_gpu) over a local AF_UNIX
socket using deterministic s16le mono PCM frames, verifying byte ordering,
exact sample count, fragmented socket delivery, and final partial-buffer delivery.
"""
from __future__ import annotations

import io
import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gpu_tts import client, config, ipc


def _synthetic_pcm_samples(count: int) -> list[int]:
    """Deterministic signed 16-bit waveform covering positive, negative, and boundary values."""
    samples: list[int] = []
    for i in range(count):
        # Asymmetric deterministic saw/triangle mix so byte-swapping (BE vs LE) is immediately caught.
        val = ((i * 257 + 1021) % 64001) - 32000
        samples.append(val)
    # Pin recognizable asymmetric boundary values at start, middle, and tail.
    if count >= 4:
        samples[0] = 0x1234        # 4660  -> LE bytes 0x34, 0x12
        samples[1] = -0x1235       # -4661 -> LE bytes 0xcb, 0xed
        samples[count // 2] = 32439   # ~0.99 * 32767
        samples[-1] = -32439          # ~-0.99 * 32767
    return samples


class SyntheticPcmStreamingRegressionTests(unittest.TestCase):
    def _serve_once(self, sock_path: Path, wire_bytes: bytes, fragment_size: int | None = None):
        """Run a one-shot AF_UNIX server sending framed IPC bytes, optionally fragmented."""
        received_req: list[dict] = []
        ready = threading.Event()
        errors: list[BaseException] = []

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(4)
        srv.settimeout(5.0)

        def run():
            ready.set()
            try:
                conn, _ = srv.accept()
                with conn:
                    f = conn.makefile("rb")
                    line = f.readline()
                    if line:
                        received_req.append(json.loads(line))
                    if fragment_size is None:
                        conn.sendall(wire_bytes)
                    else:
                        for pos in range(0, len(wire_bytes), fragment_size):
                            conn.sendall(wire_bytes[pos : pos + fragment_size])
            except BaseException as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)
            finally:
                srv.close()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        ready.wait(timeout=2.0)
        return t, received_req, errors

    def test_stream_preserves_s16le_byte_order_sample_count_and_partial_tail(self):
        # 2 full chunks of 1024 samples + 1 partial trailing chunk of 452 samples = 2500 samples.
        chunk_sizes = [1024, 1024, 452]
        total_samples = sum(chunk_sizes)
        expected_samples = _synthetic_pcm_samples(total_samples)

        wire = bytearray()
        wire += ipc.jframe({
            "event": "accepted",
            "job": 1,
            "sr": config.SAMPLE_RATE,
            "fmt": "s16le",
            "channels": 1,
        })
        offset = 0
        expected_chunk_byte_lengths: list[int] = []
        for size in chunk_sizes:
            part = expected_samples[offset : offset + size]
            offset += size
            pcm_bytes = struct.pack(f"<{size}h", *part)
            expected_chunk_byte_lengths.append(len(pcm_bytes))
            wire += ipc.frame(b"A", pcm_bytes)
        wire += ipc.jframe({
            "event": "done",
            "job": 1,
            "cancelled": False,
            "duration": round(total_samples / config.SAMPLE_RATE, 2),
            "marks": [],
            "latency": 0.01,
        })

        with tempfile.TemporaryDirectory(prefix="rocm-tts-pcm-") as td:
            sock_path = Path(td) / "daemon.sock"
            # Fragment wire bytes into odd 37-byte writes to stress read_exact reassembly.
            t, received_req, errors = self._serve_once(sock_path, bytes(wire), fragment_size=37)

            events: list[dict] = []
            pcm_chunks: list[bytes] = []
            with mock.patch.object(config, "SOCKET_PATH", sock_path):
                for kind, val in client.stream({"op": "speak", "text": "Synthetic PCM check."}):
                    if kind == "event":
                        events.append(val)
                    elif kind == "pcm":
                        pcm_chunks.append(val)

            t.join(timeout=5.0)
            self.assertEqual(errors, [])
            self.assertEqual(len(received_req), 1)
            self.assertEqual(received_req[0]["op"], "speak")

        # Verify protocol lifecycle events.
        self.assertEqual([e["event"] for e in events], ["accepted", "done"])
        self.assertEqual(events[0]["fmt"], "s16le")
        self.assertEqual(events[0]["channels"], 1)

        # Verify exact chunk boundaries including final partial-buffer delivery.
        self.assertEqual([len(c) for c in pcm_chunks], expected_chunk_byte_lengths)
        self.assertEqual(len(pcm_chunks[-1]), 452 * 2)

        # Verify exact byte ordering (little-endian s16le) and exact sample count.
        combined = b"".join(pcm_chunks)
        self.assertEqual(len(combined), total_samples * 2)
        self.assertEqual(combined[:4], b"\x34\x12\xcb\xed")
        unpacked = list(struct.unpack(f"<{total_samples}h", combined))
        self.assertEqual(len(unpacked), total_samples)
        self.assertEqual(unpacked, expected_samples)

    def test_speak_gpu_delivers_all_chunks_and_final_partial_buffer_to_player(self):
        # 1 full chunk (2400 samples) + 1 partial tail (333 samples) = 2733 samples.
        chunk_sizes = [2400, 333]
        total_samples = sum(chunk_sizes)
        expected_samples = _synthetic_pcm_samples(total_samples)
        expected_bytes = struct.pack(f"<{total_samples}h", *expected_samples)

        wire = bytearray()
        wire += ipc.jframe({"event": "accepted", "job": 2, "sr": config.SAMPLE_RATE, "fmt": "s16le", "channels": 1})
        wire += ipc.frame(b"A", expected_bytes[: 2400 * 2])
        wire += ipc.frame(b"A", expected_bytes[2400 * 2 :])
        wire += ipc.jframe({"event": "done", "job": 2, "cancelled": False, "duration": 0.06, "marks": [], "latency": 0.01})

        class FakePlayer:
            def __init__(self):
                self.buf = io.BytesIO()
                self.closed = False
                self.waited = False

            @property
            def stdin(self):
                return self

            def write(self, data: bytes) -> int:
                return self.buf.write(data)

            def flush(self) -> None:
                self.buf.flush()

            def close(self) -> None:
                self.closed = True

            def wait(self) -> int:
                self.waited = True
                return 0

        fake_player = FakePlayer()
        with tempfile.TemporaryDirectory(prefix="rocm-tts-speak-") as td:
            sock_path = Path(td) / "daemon.sock"
            t, _, errors = self._serve_once(sock_path, bytes(wire), fragment_size=53)
            with mock.patch.object(config, "SOCKET_PATH", sock_path), \
                 mock.patch.object(client, "daemon_state", return_value={"pid": 99999, "ready": True}), \
                 mock.patch.object(client, "_player", return_value=fake_player):
                res = client.speak_gpu(
                    "Streaming playback regression.",
                    lang="en",
                    voice=None,
                    play=True,
                    interrupt=False,
                    cfg=config.DEFAULTS,
                )
            t.join(timeout=5.0)
            self.assertEqual(errors, [])

        self.assertIsNotNone(res)
        self.assertEqual(res["engine"], "gpu")
        self.assertEqual(res["audio_s"], round(total_samples / config.SAMPLE_RATE, 2))
        self.assertTrue(fake_player.closed)
        self.assertTrue(fake_player.waited)
        self.assertEqual(fake_player.buf.getvalue(), expected_bytes)

    def test_read_frame_handles_truncated_eof_cleanly(self):
        # Header claims 16 bytes, but stream ends after 6 bytes.
        truncated = b"A" + struct.pack(">I", 16) + b"\x01\x02\x03\x04\x05\x06"
        self.assertIsNone(ipc.read_frame(io.BytesIO(truncated)))
        self.assertIsNone(ipc.read_frame(io.BytesIO(b"A\x00")))


if __name__ == "__main__":
    unittest.main()
