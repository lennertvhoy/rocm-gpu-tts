from pathlib import Path
import os, collections
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch
from voxcpm import VoxCPM
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
tm = m.tts_model
for n, c in tm.named_children():
    cnt = collections.Counter(str(p.dtype).replace("torch.","") for p in c.parameters())
    nparam = sum(p.numel() for p in c.parameters())/1e6
    print(f"{n:22s} {type(c).__name__:28s} {nparam:8.1f}M  {dict(cnt)}")
