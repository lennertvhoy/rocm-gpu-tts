"""usage: gen_all.py ENGINE   (engine: voxcpm6 | voxcpm10 | chatterbox | edge)"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import os, sys, json, time, subprocess
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
eng = sys.argv[1]
corpus = json.load(open(ROOT / "eval" / "corpus2.json"))
out = str(ROOT / "eval" / "out" / f"{eng}2"); os.makedirs(out, exist_ok=True)
stats = {}
def rec(i, lang, dt, dur): stats[f"{lang}{i}"] = {"gen_s": round(dt,2), "audio_s": round(dur,2), "rtf": round(dt/dur,2)}
if eng.startswith("voxcpm"):
    import torch, soundfile as sf
    from voxcpm import VoxCPM
    steps = int(eng.replace("voxcpm",""))
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); sr = m.tts_model.sample_rate
    m.generate(text="Opwarmen.", inference_timesteps=steps)
    for lang, items in corpus.items():
        for i, t in enumerate(items):
            t0=time.time(); w=m.generate(text=t, cfg_value=2.0, inference_timesteps=steps); torch.cuda.synchronize(); dt=time.time()-t0
            sf.write(f"{out}/{lang}{i}.wav", w, sr); rec(i, lang, dt, len(w)/sr)
elif eng == "chatterbox":
    import torch, soundfile as sf
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    m = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    m.generate("Opwarmen.", language_id="nl")
    for lang, items in corpus.items():
        for i, t in enumerate(items):
            t0=time.time(); w=m.generate(t, language_id=lang, exaggeration=0.5, cfg_weight=0.5); torch.cuda.synchronize(); dt=time.time()-t0
            a=w.squeeze().cpu().numpy(); sf.write(f"{out}/{lang}{i}.wav", a, m.sr); rec(i, lang, dt, len(a)/m.sr)
elif eng == "edge":
    import soundfile as sf
    voices = {"nl": "nl-BE-ArnaudNeural", "en": "en-US-AndrewMultilingualNeural"}
    for lang, items in corpus.items():
        for i, t in enumerate(items):
            mp3=f"{out}/{lang}{i}.mp3"; t0=time.time()
            subprocess.run(["edge-tts","--voice",voices[lang],"--text",t,"--write-media",mp3],check=True,capture_output=True); dt=time.time()-t0
            subprocess.run(["ffmpeg","-y","-v","error","-i",mp3,f"{out}/{lang}{i}.wav"],check=True)
            info=sf.info(f"{out}/{lang}{i}.wav"); rec(i, lang, dt, info.duration)
json.dump(stats, open(f"{out}/stats.json","w"), indent=1)
import statistics
print(eng, "mean RTF", round(statistics.mean(v["rtf"] for v in stats.values()),2), "n", len(stats))
