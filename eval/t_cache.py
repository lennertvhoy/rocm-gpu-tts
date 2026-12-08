from pathlib import Path
import os, time, sys
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch
from voxcpm import VoxCPM
L = int(sys.argv[1]) if len(sys.argv) > 1 else 1536
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
tm = m.tts_model
dt = torch.bfloat16
tm.base_lm.setup_cache(1, L, tm.device, dt); tm.residual_lm.setup_cache(1, L, tm.device, dt); tm.config.max_length = L
txt = "A quantum computer is not a faster computer. It computes with waves, and lets wrong answers cancel each other out."
for i in range(5):
    t=time.time(); w=m.generate(text=txt, cfg_value=2.0, inference_timesteps=steps); torch.cuda.synchronize(); d=time.time()-t
    print(f"L={L} steps={steps} run{i}: gen {d:.2f}s audio {len(w)/tm.sample_rate:.2f}s RTF {d/(len(w)/tm.sample_rate):.2f}", flush=True)
