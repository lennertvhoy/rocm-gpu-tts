from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import os, sys, json, time
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, soundfile as sf
from gpu_tts import config
from gpu_tts.engine import Engine
cfg = config.load()
eng = Engine(cfg)
corpus = json.load(open("eval/corpus.json"))
V = config.VOICES_DIR
def build(mode, name):
    wav = str(V / f"{name}.wav"); txt = (V / f"{name}.txt").read_text()
    if mode == "reference": return eng.tm.build_prompt_cache(reference_wav_path=wav)
    if mode == "prompt":    return eng.tm.build_prompt_cache(prompt_text=txt, prompt_wav_path=wav)
    if mode == "both":      return eng.tm.build_prompt_cache(prompt_text=txt, prompt_wav_path=wav, reference_wav_path=wav)
for mode in ("reference", "prompt", "both"):
    out = f"eval/out/mode_{mode}"; os.makedirs(out, exist_ok=True); stats = {}
    for lang, items in corpus.items():
        name = f"{lang}-male"; eng.caches[name] = build(mode, name)
        for i, t in enumerate(items):
            t0 = time.time(); a = eng.render(t, name, None, steps=6, cfg_value=2.0); dt = time.time() - t0
            sf.write(f"{out}/{lang}{i}.wav", a, eng.sr); stats[f"{lang}{i}"] = {"rtf": round(dt / (len(a) / eng.sr), 2)}
    json.dump(stats, open(f"{out}/stats.json", "w"))
    print(mode, "done", flush=True)
