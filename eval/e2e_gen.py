from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import sys, json, time
sys.path.insert(0, str(ROOT / "src"))
from gpu_tts import client
corpus = json.load(open(ROOT / "eval" / "corpus.json"))
(ROOT / "eval" / "out" / "daemon").mkdir(parents=True, exist_ok=True)
stats = {}
for lang, items in corpus.items():
    for i, t in enumerate(items):
        out = str(ROOT / "eval" / "out" / "daemon" / f"{lang}{i}.wav"); t0 = time.time(); done = None
        for kind, ev in client.stream({"op":"speak","text":t,"lang":lang,"priority":"batch","mode":"file","out":out,"interrupt":False}, first_timeout=600, idle_timeout=600):
            if kind == "event" and ev.get("event") == "done": done = ev
        dt = time.time() - t0
        stats[f"{lang}{i}"] = {"gen_s": round(dt,2), "audio_s": done["duration"], "rtf": round(dt/done["duration"],2)}
json.dump(stats, open(ROOT / "eval" / "out" / "daemon" / "stats.json","w"), indent=1)
import statistics; print("daemon mean RTF", round(statistics.mean(v["rtf"] for v in stats.values()),2))
