from pathlib import Path
import os, time, json
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "rocm-gpu-tts" / "hf"))
import torch, soundfile as sf
from voxcpm import VoxCPM
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); tm = m.tts_model
tm.base_lm.setup_cache(1, 1024, tm.device, torch.bfloat16); tm.residual_lm.setup_cache(1, 1024, tm.device, torch.bfloat16); tm.config.max_length = 1024
SAMPLE = {
 "nl": "Goedemorgen. Dit is de referentiestem voor je assistent. Ze spreekt rustig, duidelijk en vriendelijk, zodat je haar een hele dag kunt volgen. Zeven keer zeven is negenenveertig, en twaalf komma vijf procent is een achtste.",
 "en": "Good morning. This is the reference voice for your assistant. It speaks calmly, clearly and in a friendly way, so you can follow it all day. Seven times seven is forty nine, and twelve point five percent is one eighth.",
}
DESIGNS = {
 "male-a":   "A warm, calm adult male voice, clear and friendly, steady medium pace, natural and relaxed",
 "male-b":   "A confident adult male narrator with a slightly deeper voice, clear articulation, unhurried and professional",
 "male-c":   "A friendly young adult male voice, bright and clear, natural conversational pace",
 "female-a": "A warm, calm adult female voice, clear and friendly, steady medium pace, natural and relaxed",
 "female-b": "A clear, confident adult female narrator, expressive but composed, professional and unhurried",
}
m.generate(text="Opwarmen.", inference_timesteps=10)
meta = {}
for lang, text in SAMPLE.items():
    for name, desc in DESIGNS.items():
        for seed in (1, 2):
            torch.manual_seed(seed * 1000 + hash(name) % 997)
            t = time.time()
            w = m.generate(text=f"({desc}){text}", cfg_value=2.0, inference_timesteps=10)
            fn = f"voices/candidates/{lang}-{name}-s{seed}.wav"
            sf.write(fn, w, tm.sample_rate)
            meta[fn] = {"lang": lang, "design": desc, "text": text, "audio_s": round(len(w)/tm.sample_rate, 2), "gen_s": round(time.time()-t, 1)}
            print(fn, meta[fn]["audio_s"], flush=True)
json.dump(meta, open("voices/candidates/meta.json", "w"), indent=1, ensure_ascii=False)
