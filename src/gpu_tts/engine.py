"""VoxCPM2 engine on the GPU: warm model, cached reference voices, streaming synthesis."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from . import config

log = logging.getLogger("rocm-gpu-tts")


def _rms_nonsilent(a: np.ndarray, floor: float = 0.01) -> float:
    a = a.astype(np.float32)
    frame = 1024
    n = len(a) // frame
    if n == 0:
        return float(np.sqrt(np.mean(a ** 2)) + 1e-9)
    fr = a[: n * frame].reshape(n, frame)
    r = np.sqrt((fr ** 2).mean(axis=1))
    sel = r[r > max(floor * r.max(), 1e-4)]
    return float(np.sqrt((sel ** 2).mean())) if len(sel) else float(r.mean() + 1e-9)


class Engine:
    def __init__(self, cfg: dict):
        import torch
        from voxcpm import VoxCPM

        self.torch = torch
        self.cfg = cfg
        d = cfg["daemon"]
        t0 = time.time()
        model_id = d.get("model", "openbmb/VoxCPM2")
        offline_env = os.environ.get("HF_HUB_OFFLINE")
        local_only = bool(d.get("offline", True)) if offline_env is None else offline_env not in ("0", "false", "False")
        self.model = VoxCPM.from_pretrained(model_id, load_denoiser=False, local_files_only=local_only)
        self.tm = self.model.tts_model
        self.sr = int(self.tm.sample_rate)
        L = int(d["kv_cache"])
        dt = torch.bfloat16
        self.tm.base_lm.setup_cache(1, L, self.tm.device, dt)
        self.tm.residual_lm.setup_cache(1, L, self.tm.device, dt)
        self.tm.config.max_length = L
        self.caches: dict[str, object] = {}
        self.gains: dict[str, float] = {}
        log.info("model loaded in %.1fs (kv_cache=%d)", time.time() - t0, L)
        # warm up: compiles the GPU graphs for the resized static KV cache with default voices
        t1 = time.time()
        for lang in ("nl", "en"):
            v = cfg["voices"].get(lang)
            if v and self.voice_path(v).exists():
                for _ in self.stream("Opwarmen." if lang == "nl" else "Warming up.", v, None, steps=int(d["steps"]), cfg_value=float(d["cfg"])):
                    pass
        log.info("warm-up done in %.1fs", time.time() - t1)

    # ---------------------------------------------------------------- voices
    @staticmethod
    def voice_path(name: str) -> Path:
        return config.VOICES_DIR / f"{name}.wav"

    def list_voices(self) -> list[str]:
        return sorted(p.stem for p in config.VOICES_DIR.glob("*.wav"))

    def cache_for(self, name: str, styled: bool = False):
        """Prompt cache for a voice. Default: reference + continuation ("both", most stable and clearest).
        Styled requests use reference-only, which is the mode that honours a voice-design style prefix."""
        txt = config.VOICES_DIR / f"{name}.txt"
        mode = "ref" if (styled or not txt.exists()) else "both"
        key = f"{name}:{mode}"
        if key not in self.caches:
            p = self.voice_path(name)
            if not p.exists():
                raise FileNotFoundError(f"unknown voice '{name}' (have: {', '.join(self.list_voices())})")
            if mode == "both":
                self.caches[key] = self.tm.build_prompt_cache(prompt_text=txt.read_text().strip(), prompt_wav_path=str(p), reference_wav_path=str(p))
            else:
                self.caches[key] = self.tm.build_prompt_cache(reference_wav_path=str(p))
            meta = config.VOICES_DIR / f"{name}.json"
            self.gains[name] = float(json.loads(meta.read_text()).get("gain", 1.0)) if meta.exists() else 1.0
        return self.caches[key]

    def gain(self, name: str) -> float:
        self.cache_for(name)
        return self.gains.get(name, 1.0)

    # ---------------------------------------------------------------- synthesis
    def stream(self, text: str, voice: str, style: Optional[str], steps: int, cfg_value: float,
               abort: Optional[Callable[[], bool]] = None) -> Iterator[np.ndarray]:
        """Yield float32 mono audio pieces (~0.16 s each) at self.sr. Stops early when abort() is true."""
        torch = self.torch
        cache = self.cache_for(voice, styled=bool(style))
        t = f"({style}){text}" if style else text
        gen = self.tm._generate_with_prompt_cache(
            target_text=t, prompt_cache=cache, min_len=2, max_len=self._budget(cache, t), inference_timesteps=steps,
            cfg_value=cfg_value, retry_badcase=False, streaming=True)
        try:
            with torch.inference_mode():
                for wav, _, _ in gen:
                    yield wav.squeeze(0).cpu().numpy().astype(np.float32)
                    if abort is not None and abort():
                        return
        finally:
            gen.close()

    def _budget(self, cache, text: str) -> int:
        """Max generated patches that still fit the static KV cache (prompt + reference + text + output)."""
        used = 0
        for k in ("ref_audio_feat", "audio_feat"):
            v = cache.get(k) if isinstance(cache, dict) else None
            if v is not None and hasattr(v, "shape") and len(v.shape) > 0:
                used += int(v.shape[0])
        try:
            ntok = len(self.tm.text_tokenizer(text))
        except Exception:
            ntok = len(text) // 3
        return max(40, int(self.cfg["daemon"]["kv_cache"]) - used - ntok - 24)

    def render(self, text: str, voice: str, style: Optional[str], steps: int, cfg_value: float) -> np.ndarray:
        parts = list(self.stream(text, voice, style, steps, cfg_value))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def calibrate(self, voice: str, target_rms: float) -> float:
        """Measure the voice's output level and store the gain that brings it to target_rms."""
        sample = {"nl": "Dit is een korte test om het volume van deze stem te meten.", "en": "This is a short test to measure the loudness of this voice."}
        lang = "nl" if voice.startswith("nl") else "en"
        self.gains[voice] = 1.0
        a = self.render(sample[lang] + " " + sample[lang], voice, None, steps=int(self.cfg["daemon"]["steps"]), cfg_value=float(self.cfg["daemon"]["cfg"]))
        g = float(np.clip(target_rms / _rms_nonsilent(a), 0.4, 3.0))
        meta = config.VOICES_DIR / f"{voice}.json"
        data = json.loads(meta.read_text()) if meta.exists() else {"name": voice}
        data["gain"] = round(g, 3)
        meta.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        self.gains[voice] = g
        return g


def to_pcm16(a: np.ndarray, gain: float = 1.0) -> bytes:
    return (np.clip(a * gain, -0.99, 0.99) * 32767.0).astype("<i2").tobytes()


def stretch(a: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Time-stretch (pitch preserving) with ffmpeg atempo; used only for file renders."""
    if abs(rate - 1.0) < 0.02 or len(a) == 0:
        return a
    chain = []
    r = rate
    while r > 2.0:
        chain.append("atempo=2.0"); r /= 2.0
    while r < 0.5:
        chain.append("atempo=0.5"); r /= 0.5
    chain.append(f"atempo={r:.4f}")
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-filter:a", ",".join(chain), "-f", "f32le", "-"],
                       input=a.astype("<f4").tobytes(), capture_output=True)
    if p.returncode != 0:
        return a
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float32)
