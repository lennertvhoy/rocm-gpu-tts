from pathlib import Path
import os, time, sys
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, soundfile as sf
from voxcpm import VoxCPM
t=time.time()
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
print("load s", round(time.time()-t,1), "vram MB", round(torch.cuda.memory_allocated()/1e6))
texts = {
 "nl": "Een kwantumcomputer is geen snellere computer. Hij rekent met golven, en laat foute antwoorden elkaar uitdoven. Twaalf komma vijf procent van het licht komt door als je een derde filter ertussen zet.",
 "en": "A quantum computer is not a faster computer. It computes with waves, and lets wrong answers cancel each other out.",
}
for k, txt in texts.items():
    for run in range(2):
        t=time.time()
        wav = model.generate(text=txt, cfg_value=2.0, inference_timesteps=10)
        torch.cuda.synchronize(); dt=time.time()-t
        sr = model.tts_model.sample_rate
        dur = len(wav)/sr
        print(k, "run", run, "gen s", round(dt,2), "audio s", round(dur,2), "RTF", round(dt/dur,2), "peak vram MB", round(torch.cuda.max_memory_allocated()/1e6))
    sf.write(f"eval/voxcpm_{k}.wav", wav, sr)
