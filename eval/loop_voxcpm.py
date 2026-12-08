from pathlib import Path
import os, time, sys
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
open(Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "vox_ready", "w").write("1")
txt="A quantum computer is not a faster computer. It computes with waves, and lets wrong answers cancel each other out. That is the whole idea of the talk."
for i in range(4):
    t=time.time(); wav=model.generate(text=txt, cfg_value=2.0, inference_timesteps=int(sys.argv[1]) if len(sys.argv)>1 else 6); torch.cuda.synchronize()
    print("run",i,"gen s",round(time.time()-t,2),"audio s",round(len(wav)/model.tts_model.sample_rate,2),flush=True)
