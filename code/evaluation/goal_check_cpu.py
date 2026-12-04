"""
goal_check_cpu.py - goal check (Nvidia GPU, Intel GPU "xpu", or CPU; 25 Nov) for the parents, the 50/50 child and the survivors of random birth v1 (24 Nov 2026)
(Re-uses the random_birth.py setup.)
random_birth.py - random birth, then selection (24 Nov 2026)

Binding principle: parents do not decide what the child becomes. Each child's recipe is random (Mendel):
for every layer, the Tamil share is drawn from {0, 1/4, 1/2, 3/4, 1}. Nothing steers it.
Selection happens after birth, by behaviour only:
  1. Envelope (decided 20 Nov): core sensitivity S(k) inside the parents' range, +/- TOL, at every layer,
     and the output frame (S at layer 24) inside the parents' range +/- TOL.
  2. Happy state: every layer shrinks a disturbance passing through it. Layers where BOTH parents let a
     disturbance grow are species traits (measured here, not assumed) and are not held against the child.
     A ratio counts as growth only if it is above 1 by more than 2 standard deviations of the measurement
     (two independent noise-code sets A and B).
Both parents are measured in the same run, twice (code sets A and B), which also checks the Tamil parent's
weak layer 17 from 22 Nov.
Capability (English, Tamil scripture, general English on held-out text) is measured for every child but is
NOT used for selection; it shows what the survivors can do.
"""
import argparse, json, time, gc
import numpy as np, torch
import torch.nn.functional as Fn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--n_children", type=int, default=30)
p.add_argument("--seed", type=int, default=2024)
p.add_argument("--sigma", type=float, default=0.001)
p.add_argument("--tol", type=float, default=0.05)
p.add_argument("--n_seq", type=int, default=8)
p.add_argument("--seq_len", type=int, default=128)
p.add_argument("--top", type=int, default=10, help="how many survivors to check (best first)")
p.add_argument("--copy_to", default="", help="folder to copy results to after each model (e.g. Google Drive)")
args = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"); L = 24
print("Device:", DEV, flush=True)
if DEV == "cpu": torch.set_num_threads(max(1, __import__("os").cpu_count()))
import contextlib
AC = (lambda: torch.autocast(DEV, dtype=torch.float16)) if DEV in ("cuda", "xpu") else contextlib.nullcontext; GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
tok = AutoTokenizer.from_pretrained(f"{args.models}/parent_en")
D = torch.load(f"{args.models}/eval_data.pt", weights_only=False)

# probe text: WikiText-103 validation (same source as the earlier probes), fixed for every model
val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
ids = tok("\n".join(t for t in val["text"] if t.strip()), return_tensors="pt", add_special_tokens=False).input_ids[0]
X = ids[: args.n_seq * args.seq_len].view(args.n_seq, args.seq_len).to(DEV)


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()


P_en = load(f"{args.models}/parent_en")
P_ta_cpu = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone().to(DEV) for q in l.parameters()] for l in P_ta_cpu.model.layers]  # same device as EN
del P_ta_cpu; gc.collect()
child = P_en  # shared frame; layers are overwritten per recipe


def set_recipe(W):
    with torch.no_grad():
        for k, w in enumerate(W):
            for q, e, t in zip(child.model.layers[k].parameters(), EN[k], TA[k]):
                q.copy_(e + w * (t - e))


@torch.no_grad()
def hidden(model):
    with AC():
        out = model(input_ids=X, output_hidden_states=True)
    return [h.float() for h in out.hidden_states], out.logits.float()


@torch.no_grad()
def frame_dims(model):
    hs, _ = hidden(model); dims = set()
    for l in range(3, 22):
        a = hs[l].abs(); med = a.median()
        m = (a > 100) & (a > 1000 * med)
        dims |= set(torch.nonzero(m.any(0).any(0)).flatten().tolist())
    return sorted(dims)


# ---------------- GOAL CHECK (24 Nov): understand both inherited languages, and interpret the unknown
# Unknown 1: bridge - unseen kurals (in neither parent's training) matched to their English meaning (chance 20%).
# Unknown 2: modern Tamil (Tamil Wikipedia) - a kind of Tamil neither parent was trained on.
import re
norm = lambda t: re.sub(r"[^\u0B80-\u0BFF]", "", t)
def couplet(t): return norm(re.sub(r"\[/INST\].*", "", t.replace("<s>[INST]", ""), flags=re.S))
kb = load_dataset("kodebot/Thirukural_tamil_with_meaning")
seen = {couplet(r["text"]) for r in kb["train"]}; unseen = {couplet(r["text"]) for r in kb["test"]}
pairs = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
         if r["Kural"] and r["EnglishMeaning"] and norm(r["Kural"]) in unseen]
if len(pairs) < 60:
    pairs = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
             if r["Kural"] and r["EnglishMeaning"] and norm(r["Kural"]) not in seen]
pairs = [pairs[i] for i in np.random.default_rng(11).permutation(len(pairs))[:120]]
try:
    wt = load_dataset("wikimedia/wikipedia", "20231101.ta", split="train", streaming=True)
    txt = "\n".join(r["text"] for _, r in zip(range(300), wt))
    tw = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    TAWIKI = tw[: (len(tw) // 256) * 256].view(-1, 256)[:40]
except Exception as e:
    print("Tamil Wikipedia not available:", e); TAWIKI = None


@torch.no_grad()
def cond_nll(prefix, target):
    a = tok(prefix, add_special_tokens=False).input_ids; b = tok(target, add_special_tokens=False).input_ids
    x = torch.tensor([a + b], device=DEV)
    with AC():
        lg = child(input_ids=x).logits.float()[0, len(a) - 1:-1]
    return float(Fn.cross_entropy(lg, torch.tensor(b, device=DEV)).item())


def bridge():
    r2 = np.random.default_rng(5); N = len(pairs); hit = 0
    for i, (k, e) in enumerate(pairs):
        cands = [i] + list(r2.choice([j for j in range(N) if j != i], 4, replace=False))
        sc = [cond_nll(k + "\nIn English:", " " + pairs[j][1]) for j in cands]
        hit += int(np.argmin(sc) == 0)
    return hit / N


def goal(W):
    set_recipe(W)
    return dict(bridge=bridge(), ppl_ta_wiki=ppl(TAWIKI) if TAWIKI is not None else None)



@torch.no_grad()
def ppl(Xe, bs=8):
    nll, n = 0.0, 0
    for i in range(0, len(Xe), bs):
        xb = Xe[i:i + bs].to(DEV)
        with AC():
            lg = child(input_ids=xb).logits.float()
        nll += Fn.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum").item()
        n += xb[:, 1:].numel()
    return float(np.exp(nll / n))


SURV = json.load(open("survivors_v1.json"))[: args.top]
import os, shutil
models = {"parent_en": [0.0] * L, "parent_ta": [1.0] * L, "child_avg": [0.5] * L}
models.update({"child_%d" % c["id"]: c["recipe"] for c in SURV})
G = {}
for name, W in models.items():
    G[name] = goal(W); set_recipe(W)
    G[name].update(ppl_en=ppl(D["en_test"]), ppl_ta=ppl(D["ta_test"]), ppl_gen=ppl(D["gen_test"]))
    print(name, {k: round(v, 3) if v is not None else None for k, v in G[name].items()}, flush=True)
    json.dump(dict(n_pairs=len(pairs), n_tawiki=0 if TAWIKI is None else len(TAWIKI), results=G), open("goal_check_results.json", "w"), indent=1)
    if args.copy_to and os.path.isdir(args.copy_to): shutil.copy("goal_check_results.json", args.copy_to)

n = len(pairs); se = lambda p: np.sqrt(max(p * (1 - p), 1e-6) / max(n, 1))
ln = ["=" * 72, "GOAL CHECK - understand both inherited languages, and interpret the unknown", "=" * 72, "",
      f"Unknown 1, bridge: {n} unseen kurals, pick the right English meaning of 5 (chance 20%; 1 s.e. about {se(0.25):.0%}).",
      "Unknown 2: modern Tamil from Tamil Wikipedia, which neither parent was trained on (perplexity, lower is better).", "",
      f"   {'model':<12}{'EN (inherited)':>15}{'TA (inherited)':>15}{'EN general':>11}{'bridge':>8}{'modern Tamil':>14}"]
for k, v in G.items():
    mt = f"{v['ppl_ta_wiki']:14.2f}" if v.get("ppl_ta_wiki") is not None else f"{'n/a':>14}"
    ln.append(f"   {k:<12}{v['ppl_en']:15.2f}{v['ppl_ta']:15.3f}{v['ppl_gen']:11.2f}{v['bridge']:8.0%}{mt}")
kids = {k: v for k, v in G.items() if k.startswith("child_")}
bp = max(G["parent_en"]["bridge"], G["parent_ta"]["bridge"]); kb = max(kids, key=lambda k: kids[k]["bridge"])
ln.append("")
ln.append(f"Bridge: best child {kb} {kids[kb]['bridge']:.0%} vs best parent {bp:.0%} -> "
          + ("interprets the unknown better than its parents" if kids[kb]["bridge"] - bp > 2 * se(max(kids[kb]["bridge"], bp)) else "no better than its parents"))
if G["parent_ta"].get("ppl_ta_wiki") is not None:
    mp = min(G["parent_en"]["ppl_ta_wiki"], G["parent_ta"]["ppl_ta_wiki"]); km = min(kids, key=lambda k: kids[k]["ppl_ta_wiki"])
    ln.append(f"Modern Tamil: best child {km} {kids[km]['ppl_ta_wiki']:.2f} vs best parent {mp:.2f} -> "
              + ("better than both parents" if kids[km]["ppl_ta_wiki"] < mp else "not better than both parents"))
txt = "\n".join(ln); print(txt); open("goal_check_report.txt", "w").write(txt)
if args.copy_to and os.path.isdir(args.copy_to): shutil.copy("goal_check_report.txt", args.copy_to)
