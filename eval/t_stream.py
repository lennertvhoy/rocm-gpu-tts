from pathlib import Path
import os, time
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, numpy as np
from voxcpm import VoxCPM
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); tm = m.tts_model
tm.base_lm.setup_cache(1, 1024, tm.device, torch.bfloat16); tm.residual_lm.setup_cache(1, 1024, tm.device, torch.bfloat16); tm.config.max_length = 1024
txt = "A quantum computer is not a faster computer. It computes with waves, and lets wrong answers cancel each other out. That is the whole idea."
m.generate(text="Warm up.", inference_timesteps=6); m.generate(text=txt, inference_timesteps=6)
for run in range(2):
    t0=time.time(); first=None; tot=0; n=0
    for ch in m.generate_streaming(text=txt, cfg_value=2.0, inference_timesteps=6):
        a=np.asarray(ch).reshape(-1); n+=1
        if first is None: first=time.time()-t0
        tot+=len(a)
        if n<=4 or n%10==0: print(f"  chunk {n}: {len(a)/tm.sample_rate:.2f}s audio at t={time.time()-t0:.2f}s", flush=True)
    dt=time.time()-t0
    print(f"run{run}: first chunk {first:.2f}s, total gen {dt:.2f}s for {tot/tm.sample_rate:.2f}s audio (RTF {dt/(tot/tm.sample_rate):.2f}), chunks {n}", flush=True)
