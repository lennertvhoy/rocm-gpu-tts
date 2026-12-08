# Reference Voices

Reference voices live in `${XDG_DATA_HOME:-~/.local/share}/rocm-gpu-tts/voices/` (or `$ROCM_GPU_TTS_VOICES_DIR`).
Each voice consists of up to three files sharing a stem `<name>`:

- `<name>.wav` — 5–15 seconds of clean 48 kHz mono s16le reference speech (required)
- `<name>.txt` — exact transcript of the clip (optional; enables VoxCPM2's more stable reference+continuation prompt cache)
- `<name>.json` — metadata and calibrated output `gain` (created automatically by `gpu-tts voice-add` / `gpu-tts calibrate`)

No `.wav` audio files are committed to this repository. You can either:

1. **Generate synthetic Apache-2.0-safe reference voices** with VoxCPM2's voice-design prompt mode:
   ```bash
   python eval/make_voices.py
   ```
   Then copy your preferred candidates from `voices/candidates/` into `${XDG_DATA_HOME:-~/.local/share}/rocm-gpu-tts/voices/`
   as `nl-male.wav`, `nl-female.wav`, `en-male.wav`, `en-female.wav` (along with matching `.txt` transcripts) and run:
   ```bash
   gpu-tts warm
   gpu-tts calibrate
   ```

2. **Register your own clean voice clip** (only use voices you have the right to clone):
   ```bash
   gpu-tts voice-add my-voice clip.wav --lang en --note "Clear narrator"
   ```
