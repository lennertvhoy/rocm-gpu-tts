# Evaluation Log

Method: synthesize a fixed corpus per engine, transcribe the audio with Whisper `large-v3-turbo` (GPU), and compute the word error
rate (WER) against the input text after normalising numbers and `"kjoebit"` (Dutch phonetic respelling of "qubit") (`score.py` / `score2.py`).
WER measures intelligibility only, not naturalness.

Corpora:
- `corpus.json`: 10 Dutch + 6 English hand-picked difficult sentences (numbers, units, technical terms, assistant replies).
- `corpus2.json`: 40 Dutch educational sentences (quantum-computing script) + 24 English assistant-style sentences.

Test hardware: AMD Radeon RX 7800 XT (RDNA 3 / `gfx1101`, 16 GB VRAM), ROCm 7.2, PyTorch 2.14.1+rocm7.2.

## Engine comparison (`corpus.json`, 16 sentences, unconditioned random voices)

| Engine | Dutch WER | English WER | RTF |
|---|---|---|---|
| Edge (`nl-BE-ArnaudNeural`, `en-US-AndrewMultilingualNeural`) | 7.6 % | 1.2 % | 0.39 (incl. network) |
| Chatterbox multilingual (0.5B) | 12.8 % | 0.9 % | 1.11 |
| VoxCPM2, 6 steps, default 8192 KV cache | 10.4 % | 0.0 % | 0.96 |
| VoxCPM2, 10 steps, default 8192 KV cache | 9.5 % | 0.0 % | 1.03 |

## Speed optimization on VoxCPM2 (ROCm, `gfx1101`)

- Without `MIOPEN_FIND_MODE=FAST`, the first call per tensor shape took ~60 s (MIOpen autotuning); with it, warm calls are fast.
- GPU utilization was 95–99 %, confirming the bottleneck was real GPU work rather than Python overhead. Kernel profiling (`kprof_voxcpm.py`)
  showed an fp32 batched GEMM (attention over the full 8192-position static KV cache) consuming ~32 % of GPU time per base LM step.
- Resizing the static KV cache to 1024 positions (`setup_cache` on both LMs; one-time re-compile of ~60 s) brought RTF down to **0.38–0.42**
  (**~2.6x faster**). Further shrinking to 512 or 768 positions gave no additional speedup.
- Streaming (`generate_streaming`): first audio chunk in **0.07–0.22 s**, followed by ~0.16 s of audio every ~65 ms.
- Diffusion steps: 6 vs. 10 steps had minimal impact on speed (RTF 0.96 vs. 1.03 before KV resize) and only a small difference in WER.

## Prompt-cache voice modes (`corpus2.json`, 40 Dutch + 24 English, voice `"male-b"`, 6 steps, KV cache 1024)

| Mode | Dutch WER | English WER |
|---|---|---|
| Reference audio only | 10.6 % | 0.9 % |
| **Reference + continuation ("both", default)** | **8.6 %** | **1.2 %** |
| Edge (`Arnaud` / `Andrew`) | 9.0 % | 1.7 % |

On the smaller `corpus.json`: reference-only 8.4 %, continuation-only 8.5 %, both 5.3 % (Dutch). Differences of this size are within
measurement noise for a few dozen sentences; the takeaway is intelligibility parity with cloud Edge neural voices while running 100% locally.

## Voice candidates (`make_voices.py` / `score_voices.py`)

20 synthetic candidate voices were generated from text descriptions (5 designs × 2 seeds × 2 languages) and scored for WER,
speaking rate (target 2.7–3.1 words/s), and RMS loudness. Per-voice loudness is equalised through calibrated gain (`gpu-tts calibrate`).

## End-to-end daemon latency & pre-emption

- Interactive `say --no-play`: first audio in **0.09–0.37 s**.
- Batch pre-emption: while a 31-minute `tts-render` batch job was running, interactive requests received their first audio chunk in
  **0.12–0.17 s** and the batch job resumed cleanly afterwards.
- Resource footprint: daemon RSS ~3.6 GB (~3.0 GB anonymous), GPU VRAM ~8.2 GB (~10 GiB peak during load), cold start 36–62 s.
