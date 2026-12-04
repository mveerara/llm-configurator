"""
persist_parents.py - keep the two parents in Google Drive so they are built once, not every session.

Only what differs from the base is stored: decoder layers 1-24 of each parent (embeddings, head and final norm
are frozen, so they equal the base), in float32 so the restored parents are exact. About 1.4 GB per parent.
  --save     /content/models -> Drive
  --restore  Drive -> /content/models (base + stored layers, then saved as normal model folders)
"""
import argparse, json, os, shutil
import torch
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--drive_dir", default="/content/drive/MyDrive/Independent Research/"
               "LLM Configurator - Noise-Gated Layer-wise Merging (2026)/models")
p.add_argument("--models", default="/content/models")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--save", action="store_true"); g.add_argument("--restore", action="store_true")
a = p.parse_args()
EXTRA = ["eval_data.pt", "parents_build.json"]

if a.save:
    os.makedirs(a.drive_dir, exist_ok=True)
    for name in ("en", "ta"):
        m = AutoModelForCausalLM.from_pretrained(f"{a.models}/parent_{name}", torch_dtype=torch.float32)
        sd = {k: v.contiguous() for k, v in m.state_dict().items() if ".layers." in k}
        save_file(sd, f"{a.drive_dir}/parent_{name}_layers.safetensors")
        print(f"saved parent_{name}: {len(sd)} tensors")
    for f in EXTRA:
        if os.path.exists(f"{a.models}/{f}"): shutil.copy(f"{a.models}/{f}", f"{a.drive_dir}/{f}")
    json.dump(dict(base=a.base, note="decoder layers only; rest equals base"), open(f"{a.drive_dir}/README.json", "w"))
    print("Parents saved to Drive:", a.drive_dir)
else:
    os.makedirs(a.models, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    for name in ("en", "ta"):
        m = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32)
        missing, unexpected = m.load_state_dict(load_file(f"{a.drive_dir}/parent_{name}_layers.safetensors"), strict=False)
        assert not unexpected and all(".layers." not in k for k in missing), "stored layers do not match the base"
        m.save_pretrained(f"{a.models}/parent_{name}", safe_serialization=True); tok.save_pretrained(f"{a.models}/parent_{name}")
        print(f"restored parent_{name}")
    for f in EXTRA:
        if os.path.exists(f"{a.drive_dir}/{f}"): shutil.copy(f"{a.drive_dir}/{f}", f"{a.models}/{f}")
    print("Parents restored from Drive")
