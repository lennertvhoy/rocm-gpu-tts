from pathlib import Path
import os, re, json, statistics
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, soundfile as sf, torchaudio, jiwer, numpy as np
from num2words import num2words
from transformers import pipeline
meta = json.load(open("voices/candidates/meta.json"))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device="cuda")
def norm(t, lang):
    def num(m):
        s=m.group(0).replace(",", ".")
        try: return " "+num2words(float(s) if "." in s else int(s), lang=lang)+" "
        except Exception: return m.group(0)
    t=re.sub(r"\d+(?:[.,]\d+)?", num, t.lower()); t=re.sub(r"[^\w\s]"," ",t); return " ".join(t.split())
rows=[]
for fn, m in meta.items():
    a, sr = sf.read(fn, dtype="float32"); a16 = torchaudio.functional.resample(torch.from_numpy(a), sr, 16000).numpy()
    out = asr({"raw": a16, "sampling_rate": 16000}, generate_kwargs={"language": "dutch" if m["lang"]=="nl" else "english", "task": "transcribe"})["text"]
    wer = jiwer.wer(norm(m["text"], m["lang"]), norm(out, m["lang"]))
    words = len(norm(m["text"], m["lang"]).split())
    rms = float(np.sqrt(np.mean(a**2))); peak=float(np.abs(a).max())
    rows.append((fn.split("/")[-1], round(wer,3), round(words/m["audio_s"],2), round(rms,3), round(peak,2)))
for r in sorted(rows): print(r)
