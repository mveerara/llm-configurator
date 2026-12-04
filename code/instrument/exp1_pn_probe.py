"""
Experiment 1 - PN-probe sensitivity map: where is the optimized layer?
LLM Configurator - Noise-Gated Layer-wise Merging (2026)

Idea (from direct-sequence spread spectrum):
  Inject a known +/-1 pseudo-noise (PN) code into ONE layer k at a tiny amplitude,
  well below the band's lower edge (default sigma 0.001, about 60 dB per layer).
  Then measure what reaches the output, and correlate it with the same code.
  Antithetic pairs (+code, -code) cancel first-order noise, like a matched filter.

For every layer k it reports:
  S(k)  output sensitivity: KL divergence of next-token predictions, clean vs probed
  G(k)  code pass-through: correlation of the final-layer change with the injected code
  P(k,j) propagation: drift at every later layer j caused by a probe at layer k

The optimized layer is where S(k) flattens: probes beyond it barely move the output.

Run: run_exp1.bat (or: venv\\Scripts\\python exp1_pn_probe.py)
About 60-70 minutes on CPU. Progress is saved after every batch;
if it stops, run it again and it resumes. Results: exp1_summary.txt, exp1_sensitivity.csv,
exp1_propagation.csv, exp1_sensitivity.png
"""

import gc
import os
import math
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--seq_len", type=int, default=128)
p.add_argument("--n_seq", type=int, default=32)          # 32 x 128 = 4,096 tokens
p.add_argument("--batch", type=int, default=4)
p.add_argument("--codes", type=int, default=2)           # PN codes per layer (each run +/-)
p.add_argument("--sigma", type=float, default=0.001)     # probe strength, below the band
p.add_argument("--tag", default="exp1")
args = p.parse_args()

torch.manual_seed(0)
DEVICE = "cpu"
print(f"Device: {DEVICE} | torch {torch.__version__}")

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEVICE).eval()
layers = model.model.layers
L = len(layers)
D = model.config.hidden_size
print(f"Model: {args.model} | decoder layers: {L} | hidden size: {D}")

text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
need = args.seq_len * args.n_seq
ids = ids[:need].view(args.n_seq, args.seq_len)
batches = list(torch.split(ids, args.batch))
print(f"Data: {args.n_seq} sequences x {args.seq_len} tokens = {need} tokens")

# ---------------------------------------------------------------- probe hook
state = {"layer": None, "code": None, "sign": 0.0}


def make_hook(idx):
    def hook(module, inputs, output):
        if state["layer"] != idx or state["sign"] == 0.0:
            return output
        h = output[0] if isinstance(output, tuple) else output
        rms = h.pow(2).mean(dim=-1, keepdim=True).sqrt()
        c = state["code"][: h.shape[0], : h.shape[1], :].to(h.dtype)
        h = h + state["sign"] * args.sigma * rms * c
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        return h
    return hook


hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]

# fixed +/-1 PN codes, one tensor per code index, shape [batch, seq, D]
gen = torch.Generator().manual_seed(2026)
codes = [torch.randint(0, 2, (args.batch, args.seq_len, D), generator=gen).float() * 2 - 1
         for _ in range(args.codes)]


@torch.no_grad()
def run(b):
    out = model.model(b, output_hidden_states=True)
    # per-layer states for drift, plus the final normed state that feeds the output head
    return list(out.hidden_states[1:]) + [out.last_hidden_state]


@torch.no_grad()
def logp_rows(h_final):
    """Log-probabilities one sequence at a time, to keep memory low."""
    return [F.log_softmax(model.lm_head(h_final[r]), dim=-1) for r in range(h_final.shape[0])]


@torch.no_grad()
def kl_vs(lp0_rows, h_final):
    total = 0.0
    for r, lp0 in enumerate(lp0_rows):
        lp1 = F.log_softmax(model.lm_head(h_final[r]), dim=-1)
        total += (lp0.exp() * (lp0 - lp1)).sum(-1).mean().item()
        del lp1
    return total / len(lp0_rows)


def angular(a, b):
    cos = F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)
    return (torch.arccos(cos) / math.pi).mean().item()


# ---------------------------------------------------------------- main loop
S = np.zeros(L)                 # KL sensitivity per probed layer
G = np.zeros(L)                 # PN pass-through gain at the final hidden layer
P = np.zeros((L, L))            # drift at layer j from a probe at layer k
n_runs = len(batches) * args.codes
ckpt = f"{args.tag}_partial.npz"
start = 0
if os.path.exists(ckpt):
    z = np.load(ckpt)
    if int(z["n_batches"]) == len(batches) and int(z["codes"]) == args.codes and float(z["sigma"]) == args.sigma:
        S, G, P, start = z["S"], z["G"], z["P"], int(z["done"])
        print(f"Resuming from checkpoint: {start}/{len(batches)} batches already done")

t0 = time.time()
for bi, b in enumerate(batches):
    if bi < start:
        continue
    state["layer"], state["sign"] = None, 0.0
    h0 = run(b)
    lp0_rows = logp_rows(h0[-1])  # h0[-1] = final normed state
    for k in range(L):
        for ci, code in enumerate(codes):
            state["layer"], state["code"] = k, code
            diffs = []
            kl_pair = 0.0
            for sign in (+1.0, -1.0):
                state["sign"] = sign
                h1 = run(b)
                kl_pair += kl_vs(lp0_rows, h1[-1]) / 2
                diffs.append(h1[-1] - h0[-1])
                for j in range(k, L):
                    P[k, j] += angular(h1[j], h0[j]) / (2 * n_runs)
                del h1
            S[k] += kl_pair / n_runs
            # antithetic difference keeps the part that is linear in the code
            lin = (diffs[0] - diffs[1]) / 2
            c = code[: b.shape[0]].to(lin.dtype)
            rms0 = h0[k].pow(2).mean(dim=-1, keepdim=True).sqrt()
            injected = args.sigma * rms0 * c
            g = (lin * injected).sum() / (injected * injected).sum()
            G[k] += g.item() / n_runs
            del diffs, lin, injected
        gc.collect()
    state["sign"] = 0.0
    del h0, lp0_rows
    gc.collect()
    np.savez(ckpt, S=S, G=G, P=P, done=bi + 1, n_batches=len(batches), codes=args.codes, sigma=args.sigma)
    print(f"  batch {bi + 1}/{len(batches)} done ({time.time() - t0:.0f}s) - progress saved")

for h in hooks:
    h.remove()

# ---------------------------------------------------------------- analysis
sens = pd.DataFrame({"layer": np.arange(1, L + 1), "kl_sensitivity": S, "pn_gain_final": G})
sens["kl_rel_to_max"] = sens.kl_sensitivity / sens.kl_sensitivity.max()
sens.to_csv(f"{args.tag}_sensitivity.csv", index=False)
pd.DataFrame(P, index=[f"probe_L{k + 1}" for k in range(L)],
             columns=[f"L{j + 1}" for j in range(L)]).to_csv(f"{args.tag}_propagation.csv")

# optimized layer: first layer after which the remaining sensitivity curve stays
# within 10% of its own tail level (the flat stretch), ignoring the last 3 layers
s = sens.kl_sensitivity.values
core = s[: L - 3]
tail_level = np.median(core[len(core) // 2:])
flat = np.abs(core - tail_level) <= 0.10 * core.max()
opt = None
for i in range(len(core)):
    if flat[i:].all():
        opt = i + 1
        break

# biggest jumps in sensitivity between neighbouring layers: candidate boundaries
jumps = np.abs(np.diff(s))
top = (np.argsort(jumps)[::-1][:4] + 1).tolist()
boundaries = sorted(int(x) for x in top)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(sens.layer, sens.kl_sensitivity, marker="o", label="Output sensitivity S(k), KL")
    ax1.set_xlabel("Probed layer k")
    ax1.set_ylabel("KL divergence at output")
    if opt:
        ax1.axvline(opt, linestyle="--", color="grey")
        ax1.text(opt + 0.2, ax1.get_ylim()[1] * 0.9, f"optimized layer ~{opt}", fontsize=9)
    ax2 = ax1.twinx()
    ax2.plot(sens.layer, sens.pn_gain_final, color="tab:orange", marker="s", label="PN pass-through gain G(k)")
    ax2.set_ylabel("PN gain at final layer")
    ax1.set_title("Exp 1: output sensitivity to a tiny probe at each layer")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{args.tag}_sensitivity.png", dpi=150)
except Exception as e:
    print("Plot skipped:", e)

lines = ["=" * 64, "SUMMARY - Experiment 1, PN-probe sensitivity map", "=" * 64,
         f"Model {args.model}, {L} layers, {need} tokens, {args.codes} PN codes x 2 signs, "
         f"probe sigma {args.sigma}",
         "",
         "Per probed layer: KL output sensitivity (x1e-6), relative to max, PN gain at final layer:"]
for _, r in sens.iterrows():
    lines.append(f"  L{int(r.layer):>2}  S={r.kl_sensitivity * 1e6:10.3f}   rel={r.kl_rel_to_max:5.2f}   G={r.pn_gain_final:7.3f}")
lines += ["",
          f"Optimized layer (start of the flat stretch, last 3 layers excluded): {opt}",
          f"Largest sensitivity jumps between layers (candidate boundaries): {boundaries}",
          f"Runtime: {time.time() - t0:.0f}s",
          f"Files: {args.tag}_sensitivity.csv, {args.tag}_propagation.csv, {args.tag}_sensitivity.png"]
summary = "\n".join(lines)
print(summary)
with open(f"{args.tag}_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)
