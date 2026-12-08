from pathlib import Path
import os, time
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
t=time.time(); model = ChatterboxMultilingualTTS.from_pretrained(device="cuda"); print("load s", round(time.time()-t,1), "sr", model.sr, flush=True)
texts = {
 "nl": "Een kwantumcomputer is geen snellere computer. Hij rekent met golven, en laat foute antwoorden elkaar uitdoven. Twaalf komma vijf procent van het licht komt door als je een derde filter ertussen zet.",
 "en": "A quantum computer is not a faster computer. It computes with waves, and lets wrong answers cancel each other out.",
}
for k, txt in texts.items():
    for run in range(2):
        t=time.time()
        wav = model.generate(txt, language_id=k, exaggeration=0.5, cfg_weight=0.5)
        torch.cuda.synchronize(); dt=time.time()-t
        a = wav.squeeze().cpu().numpy(); dur=len(a)/model.sr
        print(k, "run", run, "gen s", round(dt,2), "audio s", round(dur,2), "RTF", round(dt/dur,2), "peak vram MB", round(torch.cuda.max_memory_allocated()/1e6), flush=True)
    sf.write(f"eval/cb_{k}.wav", a, model.sr)
