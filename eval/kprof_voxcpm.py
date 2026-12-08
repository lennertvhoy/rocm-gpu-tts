from pathlib import Path
import os, time
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch
from torch.profiler import profile, ProfilerActivity
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
txt="A quantum computer is not a faster computer. It computes with waves."
model.generate(text=txt, cfg_value=2.0, inference_timesteps=6); torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    wav=model.generate(text=txt, cfg_value=2.0, inference_timesteps=6); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70))
