from pathlib import Path
import os, time, cProfile, pstats, io
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch
from voxcpm import VoxCPM
t=time.time(); model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); print("load s", round(time.time()-t,1), flush=True)
txt="A quantum computer is not a faster computer. It computes with waves."
model.generate(text=txt, cfg_value=2.0, inference_timesteps=6)   # warm
torch.cuda.synchronize()
pr=cProfile.Profile(); pr.enable(); t=time.time()
wav=model.generate(text=txt, cfg_value=2.0, inference_timesteps=6)
torch.cuda.synchronize(); dt=time.time()-t; pr.disable()
print("gen s", round(dt,2), "audio s", round(len(wav)/model.tts_model.sample_rate,2), flush=True)
s=io.StringIO(); pstats.Stats(pr,stream=s).sort_stats("cumulative").print_stats(28); print(s.getvalue()[:6000])
