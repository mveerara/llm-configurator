"""
control_check.py - two controls for the modern-Tamil result of the goal check (25 Nov 2026)
 1. The untouched base model (Qwen2.5-0.5B) on the same modern-Tamil text.
 2. Is the gap bigger than noise? Per-chunk losses, paired bootstrap over the 40 Tamil Wikipedia chunks.
Models: base, parent_en, parent_ta, child_avg, child_29, child_18. Times each model and records the hardware.
"""
import argparse, json, time, gc, contextlib
import numpy as np, torch
import torch.nn.functional as Fn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--copy_to", default="")
args = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
HW = torch.cuda.get_device_name(0) if DEV == "cuda" else DEV
print("Device:", HW, flush=True)
AC = (lambda: torch.autocast(DEV, dtype=torch.float16)) if DEV in ("cuda", "xpu") else contextlib.nullcontext
L = 24
tok = AutoTokenizer.from_pretrained(f"{args.models}/parent_en")

# the same 40 modern-Tamil chunks as the goal check (first 300 articles, 256 tokens each)
wt = load_dataset("wikimedia/wikipedia", "20231101.ta", split="train", streaming=True)
txt = "\n".join(r["text"] for _, r in zip(range(300), wt))
tw = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
TAWIKI = tw[: (len(tw) // 256) * 256].view(-1, 256)[:40]
print("modern-Tamil chunks:", len(TAWIKI), flush=True)

base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV).eval()
P_en = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_en", torch_dtype=torch.float32)
P_ta = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone() for q in l.parameters()] for l in P_ta.model.layers]
del P_en, P_ta; gc.collect()
BASE = [[q.detach().clone().cpu() for q in l.parameters()] for l in base.model.layers]


def set_layers(W=None):
    with torch.no_grad():
        for k in range(L):
            src = BASE[k] if W is None else [e + W[k] * (t - e) for e, t in zip(EN[k], TA[k])]
            for q, s in zip(base.model.layers[k].parameters(), src):
                q.copy_(s.to(DEV))


@torch.no_grad()
def chunk_nll(bs=8):
    out = []
    for i in range(0, len(TAWIKI), bs):
        xb = TAWIKI[i:i + bs].to(DEV)
        with AC():
            lg = base(input_ids=xb).logits.float()
        l = Fn.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="none").view(len(xb), -1).mean(1)
        out += l.cpu().tolist()
    return np.array(out)


SURV = {c["id"]: c["recipe"] for c in json.load(open("survivors_v1.json"))}
models = {"base": None, "parent_en": [0.0] * L, "parent_ta": [1.0] * L, "child_avg": [0.5] * L,
          "child_29": SURV[29], "child_18": SURV[18]}
R, NLL = {}, {}
for name, W in models.items():
    t0 = time.time(); set_layers(W); NLL[name] = chunk_nll()
    R[name] = dict(ppl_ta_wiki=float(np.exp(NLL[name].mean())), seconds=round(time.time() - t0, 1), hardware=HW)
    print(name, R[name], flush=True)

rng = np.random.default_rng(0); B = 5000; idx = rng.integers(0, len(TAWIKI), (B, len(TAWIKI)))
def boot(a, b):  # how much better a is than b, in % perplexity; 95% interval; share of resamples where a is better
    d = NLL[a][idx].mean(1) - NLL[b][idx].mean(1)
    pct = (np.exp(d) - 1) * 100
    return dict(gain_pct=round(float((np.exp(NLL[a].mean() - NLL[b].mean()) - 1) * 100), 2),
                ci95=[round(float(np.percentile(pct, 2.5)), 2), round(float(np.percentile(pct, 97.5)), 2)],
                share_a_better=round(float((d < 0).mean()), 4))
C = {f"{a} vs {b}": boot(a, b) for a in ("child_avg", "child_29", "child_18")
     for b in ("base", "parent_en", "parent_ta")}
json.dump(dict(results=R, comparisons=C, note="gain_pct < 0 means the first model is better (lower perplexity)"),
          open("control_check_results.json", "w"), indent=1)
ln = ["CONTROL CHECK - modern Tamil (unknown to both parents)", "", f"hardware: {HW}", ""]
ln += [f"  {k:<10} perplexity {v['ppl_ta_wiki']:.3f}   ({v['seconds']} s)" for k, v in R.items()]
ln += ["", "Paired bootstrap over 40 chunks (negative % = child better; interval excluding 0 = real difference):"]
ln += [f"  {k:<24} {v['gain_pct']:+6.2f}%   95% interval [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for k, v in C.items()]
ok = all(C[f"{c} vs {b}"]["ci95"][1] < 0 for c in ("child_avg",) for b in ("base", "parent_en", "parent_ta"))
ln += ["", "VERDICT: child_avg beats base AND both parents beyond noise -> " + ("PASS" if ok else "NOT PASSED")]
txt = "\n".join(ln); print(txt); open("control_check_report.txt", "w").write(txt)
import os, shutil
if args.copy_to and os.path.isdir(args.copy_to):
    for f in ("control_check_results.json", "control_check_report.txt"): shutil.copy(f, args.copy_to)
