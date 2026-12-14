# rocm-gpu-tts

Local neural text-to-speech on Linux creates an awkward trade-off: keeping a multi-gigabyte model resident burns 8 to 10 GiB of GPU VRAM all day, while loading it from scratch on every command adds a 40-second cold start. `rocm-gpu-tts` solves this by running **OpenBMB VoxCPM2 (2B, 48 kHz)** inside an on-demand `systemd` socket-activated daemon on AMD ROCm or NVIDIA CUDA, unloading the model automatically when idle or when the GPU is needed elsewhere. It pairs that daemon with a ~20 ms stdlib-only CLI client, a **SpeechML** Dutch/English normalizer, chaptered long-form rendering (`tts-render`), and a RAM/VRAM admission guard.

## Highlights

- **Fast local neural TTS on AMD ROCm:** ~0.4 RTF (real-time factor: synthesis time divided by audio length, so 0.4 is 2.5× faster than real time) and **0.1–0.35 s time-to-first-audio** streaming on an AMD Radeon RX 7800 XT (16 GB, `gfx1101`), achieved by resizing VoxCPM2's static KV cache (the key-value attention cache held in VRAM during generation) from 8192 to 1024 positions (~2.6× speedup).
- **Thin stdlib client + systemd socket activation:** `gpu-tts speak` starts in ~20 ms without importing PyTorch. The GPU daemon loads on demand via `systemd` user socket activation and unloads automatically after an idle timeout (default 20 min) to free ~8–10 GiB VRAM.
- **Interactive pre-emption:** Live speech pre-empts long-running `tts-render` batch jobs at chunk granularity (~0.15 s latency) and resumes the batch render automatically afterwards.
- **Configurable fallback chain:** Supports `gpu → edge → piper` (or `edge → gpu → piper`) so speech stays responsive while the model warms up, when offline, or when VRAM is busy.
- **SpeechML & Dutch/English normalizer:** SSML subset (`<speak>`, `<break>`, `<sub>`, `<say-as>`, `<lang>`, `<voice>`, `<prosody>`, `<mark>`) plus plain-text shorthands (`[pause 800ms]`, `[chapter Title]`), number/date/unit/currency expansion, Markdown cleanup, and hot-reloaded `lexicon.tsv` ([`docs/speechml.md`](docs/speechml.md)).
- **Admission guard:** Checks free RAM, Linux DRM sysfs VRAM, an optional pluggable busy-check hook (e.g. to yield the GPU during gaming or local LLM workloads), and manual `gpu-tts hold` / `release`.

## Architecture

```mermaid
flowchart LR
    CLI["say / gpu-tts / tts-render (~20 ms stdlib)"] -->|"Unix socket (systemd activation)"| GUARD["Admission Guard (RAM, VRAM, busy hook)"]
    GUARD -->|"Allowed"| DAEMON["VoxCPM2 Daemon (bf16, 1024 KV cache)"]
    DAEMON -->|"Live s16le PCM (pre-empts batch)"| PLAY["paplay / pw-cat / ffplay"]
    DAEMON -->|"Batch 48 kHz WAV"| FFMPEG["ffmpeg loudnorm + chapters"]
    CLI -.->|"Fallback 1 (optional, online)"| EDGE["Edge Neural TTS"]
    CLI -.->|"Fallback 2 (optional, offline CPU)"| PIPER["Piper CPU TTS"]
```

## Quick start

**Requirements:** Linux, Python 3.11+, AMD ROCm or NVIDIA CUDA GPU (>= 10 GiB free VRAM for VoxCPM2), `paplay`/`pw-cat`/`ffplay` for playback, and `ffmpeg` for `tts-render` / `voice-add`. Optional fallbacks: `edge-tts` and `piper-say`.

### 1. Create the daemon virtual environment

```bash
git clone https://github.com/lennertvhoy/rocm-gpu-tts.git
cd rocm-gpu-tts

mkdir -p ~/.local/share/rocm-gpu-tts
python3 -m venv ~/.local/share/rocm-gpu-tts/venv
source ~/.local/share/rocm-gpu-tts/venv/bin/activate

# Install PyTorch for AMD ROCm (for other ROCm/CUDA versions, pick the wheel URL at https://pytorch.org/get-started/locally/)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm7.2

# Install rocm-gpu-tts with daemon dependencies (use `pip install ".[daemon]"` if you plan to move or delete the clone)
pip install -e ".[daemon]"
```

### 2. Download VoxCPM2 weights (once, while online)

```bash
HF_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/rocm-gpu-tts/hf" \
HF_HUB_OFFLINE=0 \
~/.local/share/rocm-gpu-tts/venv/bin/python -c \
  "from voxcpm import VoxCPM; VoxCPM.from_pretrained('openbmb/VoxCPM2', load_denoiser=False)"
```

### 3. Add reference voices & optional systemd socket activation

Before calling named voices like `nl-female` in Step 4, register at least one reference voice. Otherwise the GPU backend has no voice clip for that name and falls back to Edge or Piper (if installed). Follow [`voices/README.md`](voices/README.md) to generate synthetic reference voices (`python eval/make_voices.py`), or register a clean 5–15 s WAV clip directly:

```bash
gpu-tts voice-add nl-female /path/to/dutch-clip.wav --lang nl --note "Dutch female"
```

Then optionally enable `systemd` user socket activation so the daemon loads on demand:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/rocm-gpu-tts.socket systemd/rocm-gpu-tts.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now rocm-gpu-tts.socket
```

### 4. Speak and render

With the Step 1 venv active, `gpu-tts` and `tts-render` are on `PATH` (while `./bin/say` lives in this repo). To call `say`, `gpu-tts`, and `tts-render` from any shell without activating the venv (~20 ms stdlib-only startup), symlink the wrappers into `~/.local/bin` (ensure `~/.local/bin` is on your `PATH`):

```bash
# Optional: expose say, gpu-tts, and tts-render on PATH outside the venv
mkdir -p ~/.local/bin
ln -sf "$PWD/bin/say" "$PWD/bin/gpu-tts" "$PWD/bin/tts-render" ~/.local/bin/
```

If you skip the symlinks above, invoke `./bin/say`, `./bin/gpu-tts`, and `./bin/tts-render` from the repository root (or activate `~/.local/share/rocm-gpu-tts/venv/bin/activate` for `gpu-tts` / `tts-render`):

```bash
# Live speech (thin client, interrupts previous utterance)
say "Build finished. All 42 tests passed."
say --lang nl --voice nl-female "Goedemorgen."
gpu-tts speak --no-play "Synthesize only and print latency JSON."

# Daemon lifecycle & diagnostics
gpu-tts status          # daemon state, VRAM usage, voices, fallback order
gpu-tts warm            # start and warm up the GPU daemon now
gpu-tts stop            # unload model immediately and free ~8-10 GiB VRAM
gpu-tts voices          # list installed reference voices
gpu-tts test            # run English + Dutch synthesis sanity check
gpu-tts config          # print effective merged configuration

# Fallback order, voices & admission guard
gpu-tts engine gpu edge piper
gpu-tts voice-default nl nl-female
gpu-tts voice-add my-voice clip.wav --lang en --note "Narrator"
gpu-tts calibrate
gpu-tts guard
gpu-tts hold "running local LLM"
gpu-tts release

# Long-form chaptered rendering (batch priority, pre-emptible by live speech)
tts-render script.txt -o talk.mp3 --title "My Talk"
tts-render - -o sample.wav --lang en <<< "Short text [pause 500ms] with a pause."
```

## Configuration & XDG paths

All paths follow XDG conventions and accept environment overrides:

| Purpose | Default Path | Environment Override |
|---|---|---|
| App data & voices | `~/.local/share/rocm-gpu-tts` | `ROCM_GPU_TTS_HOME` / `XDG_DATA_HOME` |
| Hugging Face cache | `~/.local/share/rocm-gpu-tts/hf` | `ROCM_GPU_TTS_HF_HOME` / `HF_HOME` |
| Off-`/tmp` compile & render cache | `~/.local/share/rocm-gpu-tts/cache` | `ROCM_GPU_TTS_CACHE_DIR` |
| Config & lexicon | `~/.config/rocm-gpu-tts` | `ROCM_GPU_TTS_CONFIG_DIR` / `XDG_CONFIG_HOME` |
| Daemon log | `~/.local/state/rocm-gpu-tts/daemon.log` | `ROCM_GPU_TTS_STATE_DIR` / `XDG_STATE_HOME` |
| Unix socket | `$XDG_RUNTIME_DIR/rocm-gpu-tts.sock` | `ROCM_GPU_TTS_SOCKET` |
| Systemd unit name | `rocm-gpu-tts.service` | `ROCM_GPU_TTS_SERVICE` |

Optional `~/.config/rocm-gpu-tts/config.toml` (partial overrides; see [`src/gpu_tts/config.py`](src/gpu_tts/config.py)):

```toml
[daemon]
idle_minutes = 20
steps = 6
kv_cache = 1024

[client]
order = ["gpu", "edge", "piper"]
player = "paplay"

[guard]
# Optional command checked before start and periodically while running.
# Non-zero exit code or JSON stdout {"busy": true} blocks/unloads the GPU daemon.
busy_command = ""
min_available_gib = 3.0
min_free_vram_gib = 10.0
yield_vram_gib = 1.0

[voices]
nl = "nl-male"
en = "en-male"
```

## Measured benchmarks (RX 7800 XT, ROCm 7.2)

Measured on AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM), ROCm 7.2, PyTorch 2.14.1+rocm7.2. Full scripts and raw numbers live in [`eval/`](eval/) and [`eval/RESULTS.md`](eval/RESULTS.md).

VoxCPM2 defaults to an 8192-position static KV cache, where an fp32 batched GEMM over the full cache takes ~32% of step time (RTF ~1.0). Resizing both LMs to `daemon.kv_cache = 1024` (with `MIOPEN_FIND_MODE=FAST` and `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`) drops RTF to **0.38–0.42** (~2.6× faster) while still supporting up to ~60 s per chunk.

| Engine (Whisper `large-v3-turbo` WER [word error rate, lower is better], 64 sentences: 40 NL + 24 EN) | Dutch WER | English WER |
|---|---|---|
| Cloud Edge (`nl-BE-ArnaudNeural` / `en-US-AndrewMultilingualNeural`) | 9.0 % | 1.7 % |
| **rocm-gpu-tts (VoxCPM2, reference + continuation prompt cache)** | **8.6 %** | **1.2 %** |
| VoxCPM2, reference audio only | 10.6 % | 0.9 % |

## Status & limits

- **Verified environment:** Benchmarked on Linux with an AMD Radeon RX 7800 XT (`gfx1101`, 16 GB), ROCm 7.2, PyTorch 2.14.1+rocm7.2, and Python 3.11+. Pure-Python modules (normalization, SpeechML, guard, off-`/tmp` cache, systemd fast-fail) are verified in CI without a GPU.
- **Linux-only runtime:** Depends on Unix domain sockets, optional `systemd` user socket activation, `/proc/meminfo`, and `/sys/class/drm` VRAM sysfs counters.
- **VRAM & cold-start cost:** VoxCPM2 uses ~8.2 GiB VRAM steady-state (~10 GiB peak during load) and ~3.6 GB RSS. Cold daemon startup takes ~36–62 s on RX 7800 XT; warm streaming reaches 0.1–0.35 s time-to-first-audio.
- **Weights & voice clips not bundled:** Model weights (`openbmb/VoxCPM2`) and reference `.wav` clips must be downloaded or generated locally (see [`voices/README.md`](voices/README.md)).
- **ROCm-first tuning:** CUDA GPUs work through PyTorch/VoxCPM2, but only AMD ROCm (`gfx1101`) is benchmarked here; `MIOPEN_FIND_MODE` and `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` in the systemd unit are ROCm-specific.
- **Benchmark scope:** `eval/RESULTS.md` reports Whisper WER (word error rate) on 16- and 64-sentence corpora as an intelligibility proxy, not a blind human MOS (Mean Opinion Score) naturalness evaluation.

## Development & verification

Pure-Python unit tests require only `num2words>=0.5.13` (no GPU, PyTorch, or model weights). Run them inside the Step 1 venv or any environment with `num2words` installed:

```bash
# Activate the Step 1 venv (or a test venv with `pip install num2words`)
source ~/.local/share/rocm-gpu-tts/venv/bin/activate

# Pure-Python unit tests (18 tests)
python3 -B -m unittest discover -s tests -v

# Syntax checks
bash -n bin/say bin/tts-render
python3 -B -m py_compile bin/gpu-tts src/gpu_tts/*.py tests/*.py eval/*.py
```

## Troubleshooting

- **Socket entered `failed` state:** `systemctl --user reset-failed rocm-gpu-tts.socket rocm-gpu-tts.service && systemctl --user start rocm-gpu-tts.socket`.
- **Small `/tmp` tmpfs errors (`Disk quota exceeded` / `ENOSPC`):** Keep `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, and `TRITON_CACHE_DIR` on persistent storage (configured in [`systemd/rocm-gpu-tts.service`](systemd/rocm-gpu-tts.service)).
- **Slow model load under cgroup memory throttling:** Keep `MemoryHigh=infinity` and enforce a hard `MemoryMax=12G`; low `MemoryHigh` throttles page cache and doubles load time.
- **Need VRAM back immediately:** Run `gpu-tts stop` or `gpu-tts hold "reason"`.

## Further reading

- **[ROCm Local TTS & VRAM](https://lennertvhoy.github.io/Lenny_Guides/local-ai/rocm-local-tts-and-vram/):** deep dive on resizing VoxCPM2's static KV cache from 8192 to 1024, cgroup memory traps, and VRAM admission guards in *Lenny Guides*.
- **[lennertvhoy.github.io](https://lennertvhoy.github.io/):** guides, interactive labs, and companion Linux/local-AI tools.

## License & Attribution

- Repository code: **MIT License** (see [`LICENSE`](LICENSE)).
- Default TTS model weights: **OpenBMB VoxCPM2** (**Apache-2.0**), downloaded separately from Hugging Face (`openbmb/VoxCPM2`).
