from pathlib import Path
import os, re, json, sys, statistics
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, soundfile as sf, torchaudio, jiwer
from num2words import num2words
from transformers import pipeline
corpus = json.load(open("eval/corpus2.json"))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device="cuda")
def norm(t, lang):
    t = t.lower().replace("kjoebits","qubits").replace("kjoebit","qubit")
    t = re.sub(r"\b(kubits?|cubits?|qbits?|kwbits?|kju ?bits?)\b", lambda m: "qubit"+("s" if m.group(1).endswith("s") else ""), t)
    t = t.replace("€"," euro ")
    def num(m):
        s = m.group(0).replace(",", ".")
        try:
            return " " + num2words(float(s) if "." in s else int(s), lang=lang) + " "
        except Exception: return m.group(0)
    t = re.sub(r"\d+(?:[.,]\d+)?", num, t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\b(tweeduizend)\s+(\w+)\b", r"\1 \2", t)
    return " ".join(t.split())
res = {}
engines = sys.argv[1:]
for eng in engines:
    base = f"eval/out/{eng}"
    per = {"nl": [], "en": []}; tr = {}
    for lang, items in corpus.items():
        for i, ref in enumerate(items):
            a, sr = sf.read(f"{base}/{lang}{i}.wav", dtype="float32")
            if a.ndim > 1: a = a.mean(1)
            a16 = torchaudio.functional.resample(torch.from_numpy(a), sr, 16000).numpy()
            out = asr({"raw": a16, "sampling_rate": 16000}, generate_kwargs={"language": "dutch" if lang == "nl" else "english", "task": "transcribe"})["text"]
            w = jiwer.wer(norm(ref, lang), norm(out, lang)); per[lang].append(w); tr[f"{lang}{i}"] = out.strip()
    res[eng] = {"wer_nl": round(statistics.mean(per["nl"]),3), "wer_en": round(statistics.mean(per["en"]),3), "worst": sorted(((round(v,2), f"nl{i}") for i, v in enumerate(per["nl"])), reverse=True)[:3]}
    json.dump(tr, open(f"{base}/transcripts.json","w"), indent=1, ensure_ascii=False)
    st = json.load(open(f"{base}/stats.json"))
    res[eng]["rtf"] = round(statistics.mean(v["rtf"] for v in st.values()), 2)
    print(eng, res[eng], flush=True)
