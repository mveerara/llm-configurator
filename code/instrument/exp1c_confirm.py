"""
Experiment 1c - confirmation of Exp 1b on fresh text and a new code seed (TC-3.2b)
Based on Experiment 1b - frame and core: anatomy scan, then core-only sensitivity map
LLM Configurator - Noise-Gated Layer-wise Merging (2026)

Covers test cases:
  TC-2.1  frame detected (massive activations: tokens, dimensions, emergence layer)
  TC-2.2  frame stable on a second text source (maths word problems, GSM8K)
  TC-3.1  core-only sensitivity curve S(k), frame filtered at the source, in and out
  TC-3.2  optimized layer stable across two independent code sets
  TC-3.3  phase boundaries compared with Exp 1 (layers 3 and 22)

Principle (16 Nov): the first token and massive dimensions are the frame, like stop
words in a word cloud. They are identified once, filtered early, and never probed or
measured. Probe strength is set per dimension from ordinary tokens (TF-IDF-like), so a
big channel does not get a big probe just for being big.

Run: on Colab with a GPU (about 10-20 minutes), or run_exp1b.bat on a PC.
Progress is saved after every batch.
"""

import gc
import os
import json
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
p.add_argument("--n_seq", type=int, default=16)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--codes", type=int, default=4)           # two independent sets of 2
p.add_argument("--sigma", type=float, default=0.001)
p.add_argument("--abs_thr", type=float, default=100.0)   # massive: |h| > 100
p.add_argument("--rel_thr", type=float, default=1000.0)  # and > 1000 x median |h|
p.add_argument("--tag", default="exp1c")
p.add_argument("--code_seed", type=int, default=2718)
p.add_argument("--text", default="wiki103val")
args = p.parse_args()

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | torch {torch.__version__}")
tok = AutoTokenizer.from_pretrained(args.model)
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
except TypeError:  # older transformers versions use torch_dtype
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
model = model.to(DEVICE).eval()
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
layers = model.model.layers
L = len(layers)
D = model.config.hidden_size
print(f"Model: {args.model} | layers {L} | hidden {D}")


def chunks(text, n_seq):
    ids = tok(text, return_tensors="pt").input_ids[0]
    need = args.seq_len * n_seq
    return ids[:need].view(n_seq, args.seq_len)


cfg, split = ("wikitext-103-raw-v1", "validation") if args.text == "wiki103val" else ("wikitext-2-raw-v1", "test")
wiki = "\n\n".join(load_dataset("Salesforce/wikitext", cfg, split=split)["text"])
gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm_text = "\n\n".join(q + "\n" + a for q, a in zip(gsm["question"], gsm["answer"]))
ids_wiki = chunks(wiki, args.n_seq)
ids_gsm = chunks(gsm_text, 8)
print(f"Data: WikiText {tuple(ids_wiki.shape)}, GSM8K {tuple(ids_gsm.shape)}")


@torch.no_grad()
def states(b):
    out = model.model(b.to(DEVICE), output_hidden_states=True)
    return list(out.hidden_states[1:]) + [out.last_hidden_state]


# ================================================================ PART A: anatomy scan
@torch.no_grad()
def anatomy(ids, label):
    dims, toks, per_layer = set(), set(), []
    for b in torch.split(ids, args.batch):
        hs = states(b)
        for li in range(L):
            a = hs[li].abs()
            med = a.median().item()
            mask = (a > args.abs_thr) & (a > args.rel_thr * med)
            n = int(mask.sum())
            if len(per_layer) <= li:
                per_layer.append({"layer": li + 1, "massive": 0, "max_abs": 0.0, "median_abs": med})
            per_layer[li]["massive"] += n
            per_layer[li]["max_abs"] = max(per_layer[li]["max_abs"], a.max().item())
            if n:
                idx = mask.nonzero()
                toks.update(int(t) for t in idx[:, 1].tolist())
                dims.update(int(d) for d in idx[:, 2].tolist())
        del hs
        gc.collect()
    emerge = next((r["layer"] for r in per_layer if r["massive"] > 0), None)
    print(f"  [{label}] emergence layer {emerge}; frame dims {sorted(dims)}; frame token positions {sorted(toks)}")
    return {"emergence_layer": emerge, "dims": sorted(dims), "positions": sorted(toks), "per_layer": per_layer}


print("Anatomy scan (TC-2.1, TC-2.2)...")
an_wiki = anatomy(ids_wiki, "WikiText")
an_gsm = anatomy(ids_gsm, "GSM8K")
frame_dims = sorted(set(an_wiki["dims"]) | set(an_gsm["dims"]))
frame_pos = sorted(set(an_wiki["positions"]) | set(an_gsm["positions"]) | {0})
with open(f"{args.tag}_anatomy.json", "w") as f:
    json.dump({"wikitext": an_wiki, "gsm8k": an_gsm, "frame_dims": frame_dims, "frame_positions": frame_pos}, f, indent=1)
pd.DataFrame(an_wiki["per_layer"]).to_csv(f"{args.tag}_anatomy_layers.csv", index=False)

dim_ok = torch.ones(D)
dim_ok[frame_dims] = 0.0
pos_ok = torch.ones(args.seq_len)
pos_ok[frame_pos] = 0.0
dim_ok, pos_ok = dim_ok.to(DEVICE), pos_ok.to(DEVICE)
core = pos_ok.view(1, -1, 1) * dim_ok.view(1, 1, -1)          # [1, T, D] mask: 1 = core
core_tok = pos_ok.bool()
print(f"Frame: {len(frame_dims)} dims, positions {frame_pos} -> excluded from probe and measurement")

# ================================================================ PART B: core-only probe
state = {"layer": None, "delta": None}


def make_hook(idx):
    def hook(module, inputs, output):
        if state["layer"] != idx:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h + state["delta"][: h.shape[0]].to(h.dtype)
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        return h
    return hook


hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
gen = torch.Generator().manual_seed(args.code_seed)
codes = [(torch.randint(0, 2, (args.batch, args.seq_len, D), generator=gen).float() * 2 - 1).to(DEVICE)
         for _ in range(args.codes)]


@torch.no_grad()
def logp_rows(h):
    return [F.log_softmax(model.lm_head(h[r]), dim=-1)[core_tok] for r in range(h.shape[0])]


@torch.no_grad()
def kl_vs(lp0_rows, h):
    tot = 0.0
    for r, lp0 in enumerate(lp0_rows):
        lp1 = F.log_softmax(model.lm_head(h[r]), dim=-1)[core_tok]
        tot += (lp0.exp() * (lp0 - lp1)).sum(-1).mean().item()
        del lp1
    return tot / len(lp0_rows)


def core_angular(a, b):
    m = dim_ok.to(a.dtype)
    a, b = (a * m)[:, core_tok], (b * m)[:, core_tok]
    cos = F.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    return (torch.arccos(cos) / math.pi).mean().item()


batches = list(torch.split(ids_wiki, args.batch))
nb = len(batches)
S = np.zeros((args.codes, L))
P = np.zeros((L, L))
ckpt = f"{args.tag}_partial.npz"
start = 0
if os.path.exists(ckpt):
    z = np.load(ckpt)
    if int(z["nb"]) == nb and int(z["codes"]) == args.codes:
        S, P, start = z["S"], z["P"], int(z["done"])
        print(f"Resuming from checkpoint: {start}/{nb} batches done")

print("Core-only probe (TC-3.1 to TC-3.3)...")
t0 = time.time()
for bi, b in enumerate(batches):
    if bi < start:
        continue
    state["layer"] = None
    h0 = states(b)
    lp0 = logp_rows(h0[-1])
    for k in range(L):
        # per-dimension scale from ordinary tokens (the TF-IDF step), frame dims set to 0
        scale = h0[k][:, core_tok].reshape(-1, D).std(dim=0) * dim_ok
        for ci, code in enumerate(codes):
            kl = 0.0
            for sign in (+1.0, -1.0):
                state["layer"] = k
                state["delta"] = sign * args.sigma * scale.view(1, 1, D) * code * core
                h1 = states(b)
                kl += kl_vs(lp0, h1[-1]) / 2
                for j in range(k, L):
                    P[k, j] += core_angular(h1[j], h0[j]) / (2 * args.codes * nb)
                del h1
            S[ci, k] += kl / nb
        state["layer"] = None
        gc.collect()
    del h0, lp0
    gc.collect()
    np.savez(ckpt, S=S, P=P, done=bi + 1, nb=nb, codes=args.codes)
    print(f"  batch {bi + 1}/{nb} done ({time.time() - t0:.0f}s) - progress saved")

for h in hooks:
    h.remove()

# ================================================================ analysis
def optimized_layer(s):
    core_s = s[: L - 3]
    tail = np.median(core_s[len(core_s) // 2:])
    flat = np.abs(core_s - tail) <= 0.10 * core_s.max()
    for i in range(len(core_s)):
        if flat[i:].all():
            return i + 1
    return None


def boundaries(s, n=3):
    j = np.abs(np.diff(s))
    return sorted(int(x) for x in (np.argsort(j)[::-1][:n] + 1))


def change_point(s):
    s = np.asarray(s)[: L - 1]
    best = None
    for c in range(3, len(s) - 2):
        a, b = s[:c], s[c:]
        x = np.arange(len(b))
        fit = np.polyval(np.polyfit(x, b, 1), x)
        sse = ((a - a.mean()) ** 2).sum() + ((b - fit) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c)
    return best[1]


half = args.codes // 2
S_all = S.mean(0)
S_a, S_b = S[:half].mean(0), S[half:].mean(0)
opt_all, opt_a, opt_b = optimized_layer(S_all), optimized_layer(S_a), optimized_layer(S_b)
bnd = boundaries(S_all)

exp1 = None
for cand in ("results_exp1/exp1_sensitivity.csv", "exp1_sensitivity.csv"):
    if os.path.exists(cand):
        exp1 = pd.read_csv(cand).kl_sensitivity.values
        break

out = pd.DataFrame({"layer": np.arange(1, L + 1), "S_core": S_all, "S_codeset_A": S_a, "S_codeset_B": S_b})
if exp1 is not None:
    out["S_exp1_unfiltered"] = exp1
out.to_csv(f"{args.tag}_sensitivity.csv", index=False)
pd.DataFrame(P, index=[f"probe_L{k + 1}" for k in range(L)], columns=[f"L{j + 1}" for j in range(L)]).to_csv(
    f"{args.tag}_propagation.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(out.layer, out.S_core / out.S_core.max(), marker="o", label="Exp 1b: core only (frame filtered)")
    if exp1 is not None:
        ax.plot(out.layer, exp1 / exp1.max(), marker="s", alpha=0.5, label="Exp 1: unfiltered")
    if opt_all:
        ax.axvline(opt_all, linestyle="--", color="grey")
    ax.set_xlabel("Probed layer k")
    ax.set_ylabel("Output sensitivity (relative to max)")
    ax.set_title("Frame filtered vs unfiltered: where does the output stop deviating?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{args.tag}_sensitivity.png", dpi=150)
except Exception as e:
    print("Plot skipped:", e)

cp_all, cp_a, cp_b = change_point(S_all), change_point(S_a), change_point(S_b)
same_dims = set(an_wiki["dims"]) == set(an_gsm["dims"])
same_emerge = an_wiki["emergence_layer"] == an_gsm["emergence_layer"]
stable = opt_a is not None and opt_b is not None and abs(opt_a - opt_b) <= 1
lines = ["=" * 64, "SUMMARY - Experiment 1c, confirmation on fresh text and codes", "=" * 64,
         f"Model {args.model}, {L} layers, probe sigma {args.sigma}, {args.codes} codes in 2 sets",
         "",
         "TC-2.1 frame detected:",
         f"  WikiText: emergence layer {an_wiki['emergence_layer']}, dims {an_wiki['dims']}, positions {an_wiki['positions']}",
         f"  verdict: {'PASS' if an_wiki['emergence_layer'] and an_wiki['dims'] else 'FAIL'}",
         "TC-2.2 frame stable on GSM8K:",
         f"  GSM8K: emergence layer {an_gsm['emergence_layer']}, dims {an_gsm['dims']}, positions {an_gsm['positions']}",
         f"  same dims: {same_dims}; same emergence layer: {same_emerge}; verdict: {'PASS' if same_dims and same_emerge else 'FAIL'}",
         "",
         "TC-3.1 core-only sensitivity S(k), x1e-6:"]
for i in range(L):
    lines.append(f"  L{i + 1:>2}  S={S_all[i] * 1e6:9.3f}   setA={S_a[i] * 1e6:9.3f}   setB={S_b[i] * 1e6:9.3f}")
lines += ["",
          f"TC-3.2 optimized layer: all codes {opt_all}; code set A {opt_a}; code set B {opt_b}; "
          f"verdict: {'PASS' if stable else 'FAIL'} (needs A and B within 1 layer)",
          f"TC-3.3 largest jumps after filtering: {bnd} (Exp 1 unfiltered: [2, 3, 5, 21])",
          f"TC-3.2b end of calm stretch (change point): all {cp_all}; set A {cp_a}; set B {cp_b}; "
          f"Exp 1b provisional: 12; verdict: {'PASS' if max(cp_all, cp_a, cp_b) - min(cp_all, cp_a, cp_b) <= 1 and abs(cp_all - 12) <= 1 else 'FAIL'}",
          f"Output frame check: S(24) / mean S(1-23) = {S_all[L - 1] / S_all[: L - 1].mean():.1f}",
          f"Text: {args.text}; code seed: {args.code_seed}",
          f"Runtime: {time.time() - t0:.0f}s"]
summary = "\n".join(lines)
print(summary)
with open(f"{args.tag}_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)
