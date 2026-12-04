"""
Experiment 0 - Noise floor calibration (tests H6, first look at H4)
LLM Configurator - Noise-Gated Layer-wise Merging (2026)

What it does
  1. Loads a small open model (Qwen2.5-0.5B) and a fixed text sample (WikiText-2).
  2. Runs the clean model once per batch and keeps its hidden states as the reference.
  3. Injects Gaussian noise into the output of every decoder layer, at several
     relative strengths (sigma), each repeated with several random seeds.
  4. Measures, per layer, the drift of the noisy hidden states from the clean ones
     (angular distance, as in Gromov et al.), and the final perplexity.

What it answers
  H6  Is the drift reading stable from run to run (small spread across seeds),
      and are neighbouring noise levels clearly separable?
  H4  Does drift at a middle layer predict the final quality loss (Spearman rho)?
  Band  Which noise strengths give "no measurable effect" (lower bound) and
        "about 2% perplexity loss" (upper bound)?

How to run (Windows, inside the project folder):
  python exp0_noise_floor.py
Runs on CPU in roughly 10-25 minutes. Uses the Intel Arc GPU automatically if
PyTorch can see it. Paste the printed SUMMARY back into the chat.
"""

import math
import time
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------- settings
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--seq_len", type=int, default=128)
p.add_argument("--n_seq", type=int, default=64)          # 64 x 128 = 8,192 tokens
p.add_argument("--batch", type=int, default=8)
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--sigmas", default="0.005,0.01,0.02,0.05,0.1,0.2")
p.add_argument("--lower_pct", type=float, default=0.5)   # "no measurable effect"
p.add_argument("--upper_pct", type=float, default=2.0)   # "tolerable loss"
args = p.parse_args()

SIGMAS = [float(s) for s in args.sigmas.split(",")]
SEEDS = list(range(args.seeds))

if hasattr(torch, "xpu") and torch.xpu.is_available():
    DEVICE = "xpu"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
torch.manual_seed(0)
print(f"Device: {DEVICE} | torch {torch.__version__}")

# ---------------------------------------------------------------- model and data
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
model.to(DEVICE).eval()
layers = model.model.layers
N_LAYERS = len(layers)
print(f"Model: {args.model} | decoder layers: {N_LAYERS}")

text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
need = args.seq_len * args.n_seq
ids = ids[:need].view(args.n_seq, args.seq_len)
batches = list(torch.split(ids, args.batch))
print(f"Data: {args.n_seq} sequences x {args.seq_len} tokens = {need} tokens")

# ---------------------------------------------------------------- noise hook
state = {"sigma": 0.0, "gen": None}


def add_noise(module, inputs, output):
    if state["sigma"] == 0.0:
        return output
    h = output[0] if isinstance(output, tuple) else output
    rms = h.pow(2).mean(dim=-1, keepdim=True).sqrt()
    noise = torch.randn(h.shape, generator=state["gen"], device="cpu", dtype=h.dtype)
    h = h + state["sigma"] * rms * noise.to(h.device)
    if isinstance(output, tuple):
        return (h,) + tuple(output[1:])
    return h


hooks = [layer.register_forward_hook(add_noise) for layer in layers]


def angular(a, b):
    """Mean angular distance (0..1) between token vectors, a and b: [B, T, D]."""
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)
    return (torch.arccos(cos) / math.pi).mean().item()


@torch.no_grad()
def run(batch):
    out = model(batch, labels=batch, output_hidden_states=True)
    # hidden_states[0] = embeddings, [1..N] = after each decoder layer
    return out.loss.item(), out.hidden_states[1:]


# ---------------------------------------------------------------- main loop
gens = {(s, k): torch.Generator().manual_seed(1000 * k + int(s * 1e4))
        for s in SIGMAS for k in SEEDS}
drift = {(s, k): np.zeros(N_LAYERS) for s in SIGMAS for k in SEEDS}
loss = {(s, k): 0.0 for s in SIGMAS for k in SEEDS}
base_loss = 0.0

t0 = time.time()
for bi, b in enumerate(batches):
    b = b.to(DEVICE)
    state["sigma"] = 0.0
    bl, base_h = run(b)
    base_loss += bl / len(batches)
    for s in SIGMAS:
        for k in SEEDS:
            state["sigma"], state["gen"] = s, gens[(s, k)]
            nl, noisy_h = run(b)
            loss[(s, k)] += nl / len(batches)
            for li in range(N_LAYERS):
                drift[(s, k)][li] += angular(noisy_h[li], base_h[li]) / len(batches)
    print(f"  batch {bi + 1}/{len(batches)} done ({time.time() - t0:.0f}s)")
state["sigma"] = 0.0
for h in hooks:
    h.remove()

# ---------------------------------------------------------------- tables
base_ppl = math.exp(base_loss)
rows = []
for (s, k), d in drift.items():
    ppl = math.exp(loss[(s, k)])
    for li in range(N_LAYERS):
        rows.append({"sigma": s, "seed": k, "layer": li + 1, "drift": d[li],
                     "ppl": ppl, "ppl_increase_pct": 100 * (ppl / base_ppl - 1)})
df = pd.DataFrame(rows)
df.to_csv("exp0_drift_by_layer.csv", index=False)

runs = df.groupby(["sigma", "seed"]).agg(ppl=("ppl", "first"),
                                         ppl_increase_pct=("ppl_increase_pct", "first")).reset_index()
ppl_tab = runs.groupby("sigma").ppl_increase_pct.agg(["mean", "std"]).reset_index()

checkpoints = sorted({max(1, N_LAYERS // 4), N_LAYERS // 2, (3 * N_LAYERS) // 4, N_LAYERS})
mid = N_LAYERS // 2
stab = (df[df.layer.isin(checkpoints)]
        .groupby(["sigma", "layer"]).drift.agg(["mean", "std"]).reset_index())
stab["cv_pct"] = 100 * stab["std"] / stab["mean"]

# separability of neighbouring sigmas at each checkpoint (z-score of the gap)
sep = []
for L in checkpoints:
    t = stab[stab.layer == L].sort_values("sigma").reset_index(drop=True)
    for i in range(len(t) - 1):
        lo, hi = t.loc[i], t.loc[i + 1]
        z = (hi["mean"] - lo["mean"]) / math.sqrt(hi["std"] ** 2 + lo["std"] ** 2 + 1e-12)
        sep.append({"layer": L, "sigma_lo": lo.sigma, "sigma_hi": hi.sigma, "z_gap": z})
sep = pd.DataFrame(sep)

# H4: does middle-layer drift predict final quality loss?
mid_runs = df[df.layer == mid].merge(runs, on=["sigma", "seed"], suffixes=("", "_r"))
rho, pval = spearmanr(mid_runs.drift, mid_runs.ppl_increase_pct)

# suggested band
lower = ppl_tab[ppl_tab["mean"] < args.lower_pct].sigma.max()
upper_c = ppl_tab[ppl_tab["mean"] >= args.upper_pct].sigma
upper = upper_c.min() if len(upper_c) else float("nan")

# ---------------------------------------------------------------- plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = df.groupby(["sigma", "layer"]).drift.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in SIGMAS:
        t = g[g.sigma == s]
        ax.errorbar(t.layer, t["mean"], yerr=t["std"], label=f"sigma {s}", capsize=2)
    ax.set_xlabel("Decoder layer")
    ax.set_ylabel("Angular drift from clean model")
    ax.set_title("Drift by layer for each injected noise level (error bars: spread across seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("exp0_drift_by_layer.png", dpi=150)
except Exception as e:  # plotting is optional
    print("Plot skipped:", e)

# ---------------------------------------------------------------- summary
lines = []
lines.append("=" * 64)
lines.append("SUMMARY - Experiment 0, noise floor calibration")
lines.append("=" * 64)
lines.append(f"Model {args.model}, {N_LAYERS} layers, {need} tokens, seeds {args.seeds}, device {DEVICE}")
lines.append(f"Clean perplexity: {base_ppl:.3f}")
lines.append("")
lines.append("Perplexity increase by noise level (% , mean +/- sd over seeds):")
for _, r in ppl_tab.iterrows():
    lines.append(f"  sigma {r.sigma:<6} {r['mean']:8.3f} +/- {r['std']:.3f}")
lines.append("")
lines.append(f"H6a stability - drift coefficient of variation across seeds (%), layers {checkpoints}:")
piv = stab.pivot(index="sigma", columns="layer", values="cv_pct")
lines.append(piv.round(2).to_string())
lines.append("")
lines.append("H6b separability - z-score of the drift gap between neighbouring sigmas (>3 = clearly separable):")
piv2 = sep.pivot(index=["sigma_lo", "sigma_hi"], columns="layer", values="z_gap")
lines.append(piv2.round(1).to_string())
lines.append("")
lines.append(f"H4 first look - Spearman rho, layer-{mid} drift vs final perplexity increase: "
             f"rho = {rho:.3f}, p = {pval:.2e}  (n = {len(mid_runs)} runs)")
lines.append("")
lines.append(f"Suggested band: lower bound sigma = {lower} (< {args.lower_pct}% loss), "
             f"upper bound sigma = {upper} (>= {args.upper_pct}% loss)")
lines.append(f"Runtime: {time.time() - t0:.0f}s")
lines.append("Files: exp0_drift_by_layer.csv, exp0_drift_by_layer.png, exp0_summary.txt")
summary = "\n".join(lines)
print(summary)
with open("exp0_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)
